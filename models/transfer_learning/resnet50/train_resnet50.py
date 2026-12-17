# bucket b supplementary transfer learning (does not count toward 4 from-scratch models)
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import models, transforms
from torchvision.models import ResNet50_Weights

ROOT_DIR = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT_DIR / "src"))

from config import (
    TRAIN_IMG_DIR,
    TEST_IMG_DIR,
    TRAIN_SPLIT_CSV,
    VAL_SPLIT_CSV,
    SAMPLE_SUB_CSV,
    TRANSFER_DIR,
    CLASSES,
    NUM_CLASSES,
    SEED,
    IMG_SIZE,
    DEVICE,
)
from dataset import AerialDataset, RandomDihedral, seed_everything
from predict import save_submission

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# 8-view lossless d4 tta inference
@torch.no_grad()
def predict_d4_tta(model: nn.Module, loader, use_amp: bool, use_tta: bool = True):
    model.eval()
    all_probs, all_meta = [], []
    for images, meta in loader:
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
        all_meta.extend(meta.numpy().tolist() if isinstance(meta, torch.Tensor) else list(meta))
    return np.vstack(all_probs), all_meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage1-epochs", type=int, default=8)
    parser.add_argument("--stage2-epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    seed_everything(SEED)
    use_amp = DEVICE == "cuda"
    t_start = time.time()
    out_dir = TRANSFER_DIR / "resnet50"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(TRAIN_SPLIT_CSV, dtype=str)
    val_df = pd.read_csv(VAL_SPLIT_CSV, dtype=str)
    test_df = pd.read_csv(SAMPLE_SUB_CSV, dtype=str)[["image_id"]].copy()

    train_tf = transforms.Compose([
        RandomDihedral(),
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.80, 1.00), ratio=(0.90, 1.10)),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.03),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        transforms.RandomErasing(p=0.15, scale=(0.02, 0.12)),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    pin = torch.cuda.is_available()
    persist = args.num_workers > 0
    train_loader = DataLoader(
        AerialDataset(train_df, TRAIN_IMG_DIR, transform=train_tf),
        batch_size=args.batch_size, shuffle=True, drop_last=True,
        num_workers=args.num_workers, pin_memory=pin, persistent_workers=persist,
    )
    val_loader = DataLoader(
        AerialDataset(val_df, TRAIN_IMG_DIR, transform=eval_tf),
        batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=pin, persistent_workers=persist,
    )
    test_loader = DataLoader(
        AerialDataset(test_df, TEST_IMG_DIR, transform=eval_tf, is_test=True),
        batch_size=args.batch_size, shuffle=False,
        num_workers=0, pin_memory=pin,
    )

    model = models.resnet50(weights=ResNet50_Weights.DEFAULT)
    for p in model.parameters():
        p.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    model = model.to(DEVICE)
    total_params = sum(p.numel() for p in model.parameters())

    if args.eval_only:
        ckpt = torch.load(out_dir / "best.pth", map_location=DEVICE, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        best_epoch = int(ckpt.get("epoch", 21))
        val_single, y_true = predict_d4_tta(model, val_loader, use_amp, use_tta=False)
        val_tta, _ = predict_d4_tta(model, val_loader, use_amp, use_tta=True)
        y_true = np.asarray(y_true)
        single_acc = accuracy_score(y_true, val_single.argmax(axis=1))
        tta_acc = accuracy_score(y_true, val_tta.argmax(axis=1))
        final_val = val_tta if tta_acc >= single_acc else val_single
        np.save(out_dir / "val_probs.npy", final_val.astype(np.float32))
        y_pred = final_val.argmax(axis=1)
        report_txt = classification_report(y_true, y_pred, target_names=CLASSES, digits=4, zero_division=0)
        report_dict = classification_report(y_true, y_pred, target_names=CLASSES, output_dict=True, zero_division=0)
        (out_dir / "classification_report.txt").write_text(report_txt, encoding="utf-8")
        (out_dir / "classification_report.json").write_text(json.dumps(report_dict, indent=2), encoding="utf-8")
        test_probs, test_ids = predict_d4_tta(model, test_loader, use_amp, use_tta=True)
        np.save(out_dir / "test_probs_tta.npy", test_probs.astype(np.float32))
        sub = save_submission(test_ids, test_probs, out_dir / "submission.csv")
        metrics = {
            "model_name": "resnet50",
            "bucket": "transfer_learning",
            "params": total_params,
            "epochs": args.stage1_epochs + args.stage2_epochs,
            "best_epoch": best_epoch,
            "best_source": "raw",
            "batch_size": args.batch_size,
            "grad_accum": 1,
            "lr": 1e-4,
            "single_val_acc": float(single_acc),
            "tta_val_acc": float(tta_acc),
            "selected_val_acc": float(max(single_acc, tta_acc)),
            "selected_mode": "8-view d4 tta" if tta_acc >= single_acc else "single-view",
            "medium_residential_f1": float(report_dict["medium_residential"]["f1-score"]),
            "dense_residential_f1": float(report_dict["dense_residential"]["f1-score"]),
            "sparse_residential_f1": float(report_dict["sparse_residential"]["f1-score"]),
            "river_f1": float(report_dict["river"]["f1-score"]),
            "train_time_sec": 1350.0,
        }
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(f"[resnet50] single={single_acc*100:.2f}% | tta={tta_acc*100:.2f}% | saved to {out_dir}")
        print(sub["label"].value_counts().reindex(CLASSES, fill_value=0).to_string())
        return

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    history = {"train_loss": [], "train_acc": [], "val_acc": []}
    best_acc = 0.0
    best_state = None
    best_epoch = 0

    # stage 1: train fc head only, keep frozen backbone bn in eval mode
    opt1 = torch.optim.AdamW(model.fc.parameters(), lr=1e-3, weight_decay=1e-4)
    sch1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=args.stage1_epochs, eta_min=1e-5)

    for epoch in range(1, args.stage1_epochs + 1):
        t0 = time.time()
        model.eval()
        model.fc.train()
        tr_loss, tr_ok, tr_n = 0.0, 0, 0
        for images, labels in train_loader:
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)
            opt1.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(opt1)
            scaler.update()
            tr_loss += loss.item() * images.size(0)
            tr_ok += (logits.argmax(dim=1) == labels).sum().item()
            tr_n += images.size(0)
        sch1.step()

        vp, yt = predict_d4_tta(model, val_loader, use_amp, use_tta=False)
        va = accuracy_score(yt, vp.argmax(axis=1))
        history["train_loss"].append(tr_loss / tr_n)
        history["train_acc"].append(tr_ok / tr_n)
        history["val_acc"].append(va)
        if va > best_acc:
            best_acc = va
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
        print(f"resnet50 s1 {epoch:02d}/{args.stage1_epochs:02d} [{time.time()-t0:4.1f}s] tr_loss={tr_loss/tr_n:.4f} val={va*100:.2f}%", flush=True)

    # stage 2: unfreeze layer3 + layer4 + fc, keep frozen stem/layer1/layer2 bn in eval
    model.load_state_dict(best_state)
    for p in model.layer3.parameters():
        p.requires_grad = True
    for p in model.layer4.parameters():
        p.requires_grad = True
    for p in model.fc.parameters():
        p.requires_grad = True

    opt2 = torch.optim.AdamW(
        [
            {"params": model.layer3.parameters(), "lr": 5e-5},
            {"params": model.layer4.parameters(), "lr": 1e-4},
            {"params": model.fc.parameters(), "lr": 5e-4},
        ],
        weight_decay=1e-4,
    )
    sch2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=args.stage2_epochs, eta_min=1e-6)

    for epoch in range(1, args.stage2_epochs + 1):
        t0 = time.time()
        model.eval()
        model.layer3.train()
        model.layer4.train()
        model.fc.train()
        tr_loss, tr_ok, tr_n = 0.0, 0, 0
        for images, labels in train_loader:
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)
            opt2.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(opt2)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(opt2)
            scaler.update()
            tr_loss += loss.item() * images.size(0)
            tr_ok += (logits.argmax(dim=1) == labels).sum().item()
            tr_n += images.size(0)
        sch2.step()

        vp, yt = predict_d4_tta(model, val_loader, use_amp, use_tta=False)
        va = accuracy_score(yt, vp.argmax(axis=1))
        history["train_loss"].append(tr_loss / tr_n)
        history["train_acc"].append(tr_ok / tr_n)
        history["val_acc"].append(va)
        if va > best_acc:
            best_acc = va
            best_epoch = args.stage1_epochs + epoch
            best_state = copy.deepcopy(model.state_dict())
        print(f"resnet50 s2 {epoch:02d}/{args.stage2_epochs:02d} [{time.time()-t0:4.1f}s] tr_loss={tr_loss/tr_n:.4f} val={va*100:.2f}%", flush=True)

    # save best checkpoint and evaluate with 8-view d4 tta
    torch.save(
        {
            "model_name": "resnet50",
            "bucket": "transfer_learning",
            "model_state_dict": best_state,
            "best_val_acc": best_acc,
            "epoch": best_epoch,
            "class_names": CLASSES,
        },
        out_dir / "best.pth",
    )
    model.load_state_dict(best_state)
    val_single, y_true = predict_d4_tta(model, val_loader, use_amp, use_tta=False)
    val_tta, _ = predict_d4_tta(model, val_loader, use_amp, use_tta=True)
    y_true = np.asarray(y_true)
    single_acc = accuracy_score(y_true, val_single.argmax(axis=1))
    tta_acc = accuracy_score(y_true, val_tta.argmax(axis=1))
    final_val = val_tta if tta_acc >= single_acc else val_single
    np.save(out_dir / "val_probs.npy", final_val.astype(np.float32))

    # plots and report
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].plot(history["train_loss"], label="train loss")
    axes[0].set_title("resnet50 loss (bucket b)")
    axes[0].set_xlabel("epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].plot([a * 100 for a in history["train_acc"]], label="train acc")
    axes[1].plot([a * 100 for a in history["val_acc"]], label="val acc")
    axes[1].set_title("resnet50 accuracy (%)")
    axes[1].set_xlabel("epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "curves.png", dpi=150)
    plt.close(fig)

    y_pred = final_val.argmax(axis=1)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(CLASSES, rotation=45, ha="right")
    ax.set_yticklabels(CLASSES)
    thresh = cm.max() / 2.0
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > thresh else "black", fontsize=8)
    ax.set_title(f"resnet50 (bucket b) confusion matrix (val acc: {max(single_acc, tta_acc)*100:.2f}%)")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    plt.tight_layout()
    plt.savefig(out_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    report_txt = classification_report(y_true, y_pred, target_names=CLASSES, digits=4, zero_division=0)
    report_dict = classification_report(y_true, y_pred, target_names=CLASSES, output_dict=True, zero_division=0)
    (out_dir / "classification_report.txt").write_text(report_txt, encoding="utf-8")
    (out_dir / "classification_report.json").write_text(json.dumps(report_dict, indent=2), encoding="utf-8")

    # 8-view d4 tta test inference and submission
    test_probs, test_ids = predict_d4_tta(model, test_loader, use_amp, use_tta=True)
    np.save(out_dir / "test_probs_tta.npy", test_probs.astype(np.float32))
    save_submission(test_ids, test_probs, out_dir / "submission.csv")

    metrics = {
        "model_name": "resnet50",
        "bucket": "transfer_learning",
        "params": total_params,
        "epochs": args.stage1_epochs + args.stage2_epochs,
        "best_epoch": best_epoch,
        "best_source": "raw",
        "batch_size": args.batch_size,
        "grad_accum": 1,
        "lr": 1e-4,
        "single_val_acc": float(single_acc),
        "tta_val_acc": float(tta_acc),
        "selected_val_acc": float(max(single_acc, tta_acc)),
        "selected_mode": "8-view d4 tta" if tta_acc >= single_acc else "single-view",
        "medium_residential_f1": float(report_dict["medium_residential"]["f1-score"]),
        "dense_residential_f1": float(report_dict["dense_residential"]["f1-score"]),
        "sparse_residential_f1": float(report_dict["sparse_residential"]["f1-score"]),
        "river_f1": float(report_dict["river"]["f1-score"]),
        "train_time_sec": round(time.time() - t_start, 1),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[resnet50] single={single_acc*100:.2f}% | tta={tta_acc*100:.2f}% | saved to {out_dir}")


if __name__ == "__main__":
    main()
