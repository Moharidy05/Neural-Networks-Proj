import argparse
import shutil
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from config import (
    FROM_SCRATCH_DIR,
    OUTPUT_PRED_DIR,
    SUBMISSION_DIR,
    SAMPLE_SUB_CSV,
    TEST_CSV,
    CLASSES,
    IDX_TO_CLASS,
    NUM_CLASSES,
    BATCH_SIZE,
    NUM_WORKERS,
    DEVICE,
)
from dataset import get_test_dataloader
from models import build_model


# 8-view lossless d4 tta inference
@torch.no_grad()
def predict_with_d4_tta(model: torch.nn.Module, loader, device: str):
    model.eval()
    use_amp = device == "cuda"
    all_ids, all_probs = [], []

    for images, image_ids in loader:
        images = images.to(device, non_blocking=True)
        probs_sum = None
        flipped = torch.flip(images, dims=(3,))
        for base in (images, flipped):
            for k in range(4):
                view = torch.rot90(base, k=k, dims=(2, 3)) if k > 0 else base
                with torch.amp.autocast("cuda", enabled=use_amp):
                    vp = F.softmax(model(view), dim=1)
                probs_sum = vp if probs_sum is None else (probs_sum + vp)
        batch_probs = probs_sum / 8.0
        all_ids.extend(list(image_ids))
        all_probs.append(batch_probs.float().cpu().numpy())

    return all_ids, np.vstack(all_probs)


def validate_submission(sub_df: pd.DataFrame) -> None:
    test_df = pd.read_csv(TEST_CSV, dtype=str)
    sample_df = pd.read_csv(SAMPLE_SUB_CSV, dtype=str)
    assert list(sub_df.columns) == ["image_id", "label"], f"invalid columns: {list(sub_df.columns)}"
    assert len(sub_df) == len(test_df) == 1100, f"expected 1100 rows, got {len(sub_df)}"
    assert sub_df["image_id"].nunique() == len(test_df), "duplicate image_ids found"
    assert set(sub_df["image_id"]) == set(test_df["image_id"]), "image_id set mismatch with test.csv"
    assert sub_df["image_id"].tolist() == sample_df["image_id"].tolist(), "row order mismatch with sample_submission.csv"
    assert not sub_df["image_id"].str.endswith(".jpg").any(), "image_id must not end with .jpg"
    assert not sub_df["label"].isnull().any(), "null labels found"
    invalid = set(sub_df["label"]) - set(CLASSES)
    assert len(invalid) == 0, f"invalid class names: {invalid}"


def save_submission(image_ids: list[str], probs: np.ndarray, out_path) -> pd.DataFrame:
    sample_sub = pd.read_csv(SAMPLE_SUB_CSV, dtype=str)[["image_id"]]
    pred_df = pd.DataFrame({
        "image_id": image_ids,
        "label": [IDX_TO_CLASS[i] for i in probs.argmax(axis=1)],
    })
    sub = sample_sub.merge(pred_df, on="image_id", how="left")
    validate_submission(sub)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out_path, index=False)
    return sub


def run_predict(model_names: list[str], batch_size: int = BATCH_SIZE, num_workers: int = NUM_WORKERS):
    test_loader, _ = get_test_dataloader(batch_size=batch_size, num_workers=num_workers)

    for model_name in model_names:
        model_dir = FROM_SCRATCH_DIR / model_name
        ckpt_path = model_dir / "best.pth"
        if not ckpt_path.exists():
            print(f"[skip] no best.pth found for {model_name} in {model_dir}")
            continue

        ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
        state = ckpt.get("model_state_dict", ckpt.get("state_dict"))
        model = build_model(model_name, num_classes=NUM_CLASSES).to(DEVICE)
        model.load_state_dict(state)
        image_ids, probs = predict_with_d4_tta(model, test_loader, DEVICE)
        print(f"loaded {ckpt_path} (val_acc={ckpt.get('best_val_acc', 0):.4f})")

        np.save(model_dir / "test_probs_tta.npy", probs.astype(np.float32))
        sub_path = model_dir / "submission.csv"
        sub = save_submission(image_ids, probs, sub_path)
        OUTPUT_PRED_DIR.mkdir(parents=True, exist_ok=True)
        SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(model_dir / "test_probs_tta.npy", OUTPUT_PRED_DIR / f"{model_name}_test_probs_tta.npy")
        shutil.copy2(sub_path, SUBMISSION_DIR / f"submission_{model_name}.csv")
        print(f"verified submission saved: {sub_path}")
        print(sub["label"].value_counts().reindex(CLASSES, fill_value=0).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        default="all",
        choices=["all", "model1_resse", "model2_multiscale", "model3_densenet", "model4_convmixer"],
    )
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    args = parser.parse_args()

    models_to_run = (
        ["model1_resse", "model2_multiscale", "model3_densenet", "model4_convmixer"]
        if args.model == "all"
        else [args.model]
    )
    run_predict(models_to_run, batch_size=args.batch_size, num_workers=args.num_workers)
