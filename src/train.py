import argparse
import copy
import json
import shutil
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import (
    FROM_SCRATCH_DIR,
    OUTPUT_CKPT_DIR,
    OUTPUT_PLOTS_DIR,
    OUTPUT_PRED_DIR,
    CLASSES,
    NUM_CLASSES,
    MEAN,
    STD,
    SEED,
    BATCH_SIZE,
    NUM_WORKERS,
    EPOCHS,
    WARMUP_EPOCHS,
    COOLDOWN_EPOCHS,
    LEARNING_RATE,
    MIN_LR,
    WEIGHT_DECAY,
    LABEL_SMOOTHING,
    MIX_PROB,
    MIXUP_ALPHA,
    CUTMIX_ALPHA,
    EMA_DECAY,
    GRAD_CLIP,
    DEVICE,
)
from dataset import seed_everything, get_dataloaders
from models import build_model


# exponential moving average wrapper for smoother generalization
class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = EMA_DECAY):
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k], alpha=1.0 - d)
            else:
                v.copy_(msd[k])


def make_smooth_targets(labels: torch.Tensor, num_classes: int, eps: float) -> torch.Tensor:
    one_hot = F.one_hot(labels, num_classes=num_classes).float()
    return one_hot * (1.0 - eps) + eps / num_classes


def rand_bbox(h: int, w: int, lam: float):
    cut_ratio = np.sqrt(1.0 - lam)
    cut_h = int(h * cut_ratio)
    cut_w = int(w * cut_ratio)
    cy = np.random.randint(h)
    cx = np.random.randint(w)
    y1 = int(np.clip(cy - cut_h // 2, 0, h))
    y2 = int(np.clip(cy + cut_h // 2, 0, h))
    x1 = int(np.clip(cx - cut_w // 2, 0, w))
    x2 = int(np.clip(cx + cut_w // 2, 0, w))
    return y1, y2, x1, x2


# soft-target mixup or cutmix
def apply_mixup_cutmix(images: torch.Tensor, labels: torch.Tensor, mix_prob: float):
    targets = make_smooth_targets(labels, NUM_CLASSES, LABEL_SMOOTHING)
    if np.random.rand() >= mix_prob:
        return images, targets

    perm = torch.randperm(images.size(0), device=images.device)
    if np.random.rand() < 0.5:
        lam = float(np.random.beta(MIXUP_ALPHA, MIXUP_ALPHA))
        mixed = lam * images + (1.0 - lam) * images[perm]
    else:
        lam = float(np.random.beta(CUTMIX_ALPHA, CUTMIX_ALPHA))
        _, _, h, w = images.shape
        y1, y2, x1, x2 = rand_bbox(h, w, lam)
        mixed = images.clone()
        mixed[:, :, y1:y2, x1:x2] = images[perm, :, y1:y2, x1:x2]
        lam = 1.0 - ((y2 - y1) * (x2 - x1) / float(h * w))

    mixed_targets = lam * targets + (1.0 - lam) * targets[perm]
    return mixed, mixed_targets


def soft_cross_entropy(logits: torch.Tensor, soft_targets: torch.Tensor) -> torch.Tensor:
    return -(soft_targets * F.log_softmax(logits, dim=1)).sum(dim=1).mean()


@torch.no_grad()
def evaluate_both(model: nn.Module, ema_model: nn.Module, loader, use_amp: bool):
    model.eval()
    ema_model.eval()
    loss_a, ok_a, loss_b, ok_b, total = 0.0, 0, 0.0, 0, 0
    for images, labels in loader:
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)
        n = images.size(0)
        with torch.amp.autocast("cuda", enabled=use_amp):
            la = model(images)
            lb = ema_model(images)
            loss_a += F.cross_entropy(la, labels).item() * n
            loss_b += F.cross_entropy(lb, labels).item() * n
        ok_a += (la.argmax(dim=1) == labels).sum().item()
        ok_b += (lb.argmax(dim=1) == labels).sum().item()
        total += n
    return loss_a / total, ok_a / total, loss_b / total, ok_b / total


# 8-view d4 tta validation probability export
@torch.no_grad()
def predict_val_probs(model: nn.Module, loader, use_amp: bool, use_tta: bool = True):
    model.eval()
    all_probs, all_targets = [], []
    for images, labels in loader:
        images = images.to(DEVICE, non_blocking=True)
        if not use_tta:
            with torch.amp.autocast("cuda", enabled=use_amp):
                probs = F.softmax(model(images), dim=1)
        else:
            probs_sum = None
            flipped = torch.flip(images, dims=(3,))
            for base in (images, flipped):
                for k in range(4):
                    view = torch.rot90(base, k=k, dims=(2, 3)) if k > 0 else base
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        vp = F.softmax(model(view), dim=1)
                    probs_sum = vp if probs_sum is None else (probs_sum + vp)
            probs = probs_sum / 8.0
        all_probs.append(probs.float().cpu().numpy())
        all_targets.extend(labels.numpy().tolist())
    return np.vstack(all_probs), np.asarray(all_targets)


def save_plots_and_report(model_name: str, history: dict, y_true: np.ndarray, y_pred: np.ndarray, model_dir: Path):
    # training curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].plot(history["train_loss"], label="train loss")
    axes[0].plot(history["val_loss"], label="val loss")
    axes[0].set_title(f"{model_name} loss")
    axes[0].set_xlabel("epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot([a * 100 for a in history["train_acc"]], label="train acc")
    axes[1].plot([a * 100 for a in history["val_acc"]], label="raw val acc")
    axes[1].plot([a * 100 for a in history["ema_val_acc"]], label="ema val acc")
    axes[1].set_title(f"{model_name} accuracy (%)")
    axes[1].set_xlabel("epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(model_dir / "curves.png", dpi=150)
    plt.close(fig)

    # confusion matrix
    labels_idx = list(range(NUM_CLASSES))
    cm = confusion_matrix(y_true, y_pred, labels=labels_idx)
    acc = accuracy_score(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(labels_idx)
    ax.set_yticks(labels_idx)
    ax.set_xticklabels(CLASSES, rotation=45, ha="right")
    ax.set_yticklabels(CLASSES)
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.0
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=8)
    ax.set_title(f"{model_name} confusion matrix (val acc: {acc * 100:.2f}%)")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    plt.tight_layout()
    plt.savefig(model_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # per-class report
    report_txt = classification_report(y_true, y_pred, labels=labels_idx, target_names=CLASSES, digits=4, zero_division=0)
    report_dict = classification_report(y_true, y_pred, labels=labels_idx, target_names=CLASSES, output_dict=True, zero_division=0)
    (model_dir / "classification_report.txt").write_text(report_txt, encoding="utf-8")
    (model_dir / "classification_report.json").write_text(json.dumps(report_dict, indent=2), encoding="utf-8")

    print("\n" + report_txt)
    for cls in ("medium_residential", "dense_residential", "sparse_residential", "river", "beach", "harbor"):
        m = report_dict[cls]
        print(f"hard-class | {cls:18s} P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1-score']:.4f}")
    return report_dict


def run_training(
    model_name: str,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    grad_accum: int = 1,
    lr: float = LEARNING_RATE,
    fold: int | None = None,
    num_workers: int = NUM_WORKERS,
    max_samples: int | None = None,
):
    seed_everything(SEED + (0 if fold is None else fold))
    use_amp = DEVICE == "cuda"
    t_start = time.time()

    model_dir = FROM_SCRATCH_DIR / model_name
    model_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, train_df, val_df = get_dataloaders(
        fold=fold, batch_size=batch_size, num_workers=num_workers, max_samples=max_samples
    )

    model = build_model(model_name, num_classes=NUM_CLASSES).to(DEVICE)
    ema = ModelEMA(model, decay=EMA_DECAY)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    split_tag = "80/20" if fold is None else f"fold{fold}"
    print(
        f"[{model_name} | {split_tag}] params={total_params:,} | "
        f"train={len(train_df)} | val={len(val_df)} | bs={batch_size}x{grad_accum} | device={DEVICE}",
        flush=True,
    )

    # zero weight decay on 1d norm/bias params
    decay_params = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    no_decay_params = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": WEIGHT_DECAY},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
    )

    # linear warmup + cosine annealing
    warmup = min(WARMUP_EPOCHS, max(epochs - 1, 0))
    if warmup > 0:
        s1 = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup)
        s2 = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs - warmup, 1), eta_min=MIN_LR)
        scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[s1, s2], milestones=[warmup])
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=MIN_LR)

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "ema_val_acc": []}
    best_val_acc = -1.0
    best_epoch = 0
    best_source = "raw"
    ckpt_path = model_dir / "best.pth"

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        in_cooldown = (epochs > COOLDOWN_EPOCHS) and (epoch > epochs - COOLDOWN_EPOCHS)
        active_mix_prob = 0.0 if in_cooldown else MIX_PROB

        model.train()
        optimizer.zero_grad(set_to_none=True)
        tr_loss, tr_correct, tr_total = 0.0, 0, 0
        num_batches = len(train_loader)

        for step, (images, labels) in enumerate(train_loader, 1):
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)
            mixed_images, soft_targets = apply_mixup_cutmix(images, labels, active_mix_prob)

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(mixed_images)
                loss = soft_cross_entropy(logits, soft_targets)
                scaled_loss = loss / grad_accum

            scaler.scale(scaled_loss).backward()

            if (step % grad_accum == 0) or (step == num_batches):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                ema.update(model)

            tr_loss += loss.item() * images.size(0)
            tr_correct += (logits.argmax(dim=1) == soft_targets.argmax(dim=1)).sum().item()
            tr_total += images.size(0)

        scheduler.step()
        val_loss, val_acc, ema_val_loss, ema_val_acc = evaluate_both(model, ema.ema, val_loader, use_amp)

        train_loss = tr_loss / tr_total
        train_acc = tr_correct / tr_total
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(min(val_loss, ema_val_loss))
        history["val_acc"].append(val_acc)
        history["ema_val_acc"].append(ema_val_acc)

        epoch_best = max(val_acc, ema_val_acc)
        note = ""
        if epoch_best > best_val_acc:
            best_val_acc = epoch_best
            best_epoch = epoch
            use_ema = ema_val_acc >= val_acc
            best_source = "ema" if use_ema else "raw"
            best_state = copy.deepcopy(ema.ema.state_dict() if use_ema else model.state_dict())
            torch.save(
                {
                    "model_name": model_name,
                    "model_state_dict": best_state,
                    "source": best_source,
                    "best_val_acc": best_val_acc,
                    "epoch": epoch,
                    "class_names": CLASSES,
                    "mean": MEAN,
                    "std": STD,
                },
                ckpt_path,
            )
            note = f" <-- best ({best_source})"

        phase = "cool" if in_cooldown else "mix "
        lr_now = optimizer.param_groups[0]["lr"]
        print(
            f"epoch {epoch:02d}/{epochs:02d} [{phase}] [{time.time() - t0:4.1f}s] "
            f"lr={lr_now:.2e} | tr_loss={train_loss:.4f} tr_acc={train_acc*100:5.2f}% | "
            f"val={val_acc*100:5.2f}% ema={ema_val_acc*100:5.2f}%{note}",
            flush=True,
        )

    # reload best checkpoint and export val_probs.npy, curves, confusion matrix, report
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    val_probs_single, y_true = predict_val_probs(model, val_loader, use_amp, use_tta=False)
    val_probs_tta, _ = predict_val_probs(model, val_loader, use_amp, use_tta=True)

    single_acc = accuracy_score(y_true, val_probs_single.argmax(axis=1))
    tta_acc = accuracy_score(y_true, val_probs_tta.argmax(axis=1))
    use_tta = tta_acc >= single_acc
    final_probs = val_probs_tta if use_tta else val_probs_single
    np.save(model_dir / "val_probs.npy", final_probs.astype(np.float32))

    print(f"[{model_name}] val single={single_acc*100:.2f}% | 8-view d4 tta={tta_acc*100:.2f}%", flush=True)
    report_dict = save_plots_and_report(model_name, history, y_true, final_probs.argmax(axis=1), model_dir)

    metrics = {
        "model_name": model_name,
        "bucket": "from_scratch",
        "params": total_params,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "best_source": best_source,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "lr": lr,
        "single_val_acc": float(single_acc),
        "tta_val_acc": float(tta_acc),
        "selected_val_acc": float(max(single_acc, tta_acc)),
        "selected_mode": "8-view d4 tta" if use_tta else "single-view",
        "medium_residential_f1": float(report_dict["medium_residential"]["f1-score"]),
        "dense_residential_f1": float(report_dict["dense_residential"]["f1-score"]),
        "sparse_residential_f1": float(report_dict["sparse_residential"]["f1-score"]),
        "river_f1": float(report_dict["river"]["f1-score"]),
        "train_time_sec": round(time.time() - t_start, 1),
    }
    (model_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # mirror deliverables into outputs/
    for d in (OUTPUT_CKPT_DIR, OUTPUT_PLOTS_DIR, OUTPUT_PRED_DIR):
        d.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ckpt_path, OUTPUT_CKPT_DIR / f"{model_name}_best.pth")
    shutil.copy2(model_dir / "curves.png", OUTPUT_PLOTS_DIR / f"{model_name}_curves.png")
    shutil.copy2(model_dir / "confusion_matrix.png", OUTPUT_PLOTS_DIR / f"{model_name}_confusion_matrix.png")
    shutil.copy2(model_dir / "val_probs.npy", OUTPUT_PRED_DIR / f"{model_name}_val_probs.npy")
    return max(single_acc, tta_acc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        default="all",
        choices=["all", "model1_resse", "model2_multiscale", "model3_densenet", "model4_convmixer"],
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--fold", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    models_to_run = (
        ["model1_resse", "model2_multiscale", "model3_densenet", "model4_convmixer"]
        if args.model == "all"
        else [args.model]
    )
    for m in models_to_run:
        run_training(
            model_name=m,
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            lr=args.lr,
            fold=args.fold,
            num_workers=args.num_workers,
            max_samples=args.max_samples,
        )
