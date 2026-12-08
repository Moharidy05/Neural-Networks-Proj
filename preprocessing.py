"""Preprocessing, EDA, stratified split, and PyTorch loaders for the scene data.

Run from the project root with:  python preprocessing.py
The script reads Data/labels.csv and Data/data/, then writes cleaned split CSVs
and EDA figures to Data/preprocessing_outputs/.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "Data"
IMAGE_DIR = DATA_DIR / "data"
LABELS_CSV = DATA_DIR / "labels.csv"
CLASS_NAMES = [
    "baseball_field",
    "beach",
    "dense_residential",
    "medium_residential",
    "sparse_residential",
    "forest",
    "parking_lot",
    "river",
    "storage_tanks",
    "harbor",
    "farmland",
]
CLASS_TO_INDEX = {name: index for index, name in enumerate(CLASS_NAMES)}


def load_and_clean_labels(labels_csv: Path, image_dir: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean label rows and discard records whose image is absent or unreadable.

    This happens before splitting so that the train/validation manifests are
    generated only from usable, labeled examples.
    """
    frame = pd.read_csv(labels_csv, dtype={"image_id": "string", "label": "string"})
    required = {"image_id", "label"}
    missing_columns = required - set(frame.columns)
    if missing_columns:
        raise ValueError(f"{labels_csv} is missing required columns: {sorted(missing_columns)}")

    frame = frame[["image_id", "label"]].copy()
    frame["image_id"] = frame["image_id"].str.strip()
    frame["label"] = frame["label"].str.strip().str.lower()
    before = len(frame)
    frame = frame.dropna(subset=["image_id", "label"])
    frame = frame[(frame["image_id"] != "") & (frame["label"] != "")]
    blank_rows = before - len(frame)
    duplicate_rows = int(frame["image_id"].duplicated(keep="first").sum())
    frame = frame.drop_duplicates(subset="image_id", keep="first")

    unknown = sorted(set(frame["label"]) - set(CLASS_NAMES))
    if unknown:
        raise ValueError(f"Unexpected class labels in labels.csv: {unknown}")

    invalid_images: list[str] = []
    for image_id in frame["image_id"]:
        path = image_dir / f"{image_id}.jpg"
        try:
            with Image.open(path) as image:
                image.verify()
        except (OSError, ValueError, SyntaxError):
            invalid_images.append(image_id)

    frame = frame[~frame["image_id"].isin(invalid_images)].reset_index(drop=True)
    dropped = {
        "blank_rows": blank_rows,
        "duplicate_ids": duplicate_rows,
        "missing_or_corrupt_images": len(invalid_images),
    }
    if frame.empty:
        raise ValueError("No usable labeled images remain after cleaning.")
    absent_classes = sorted(set(CLASS_NAMES) - set(frame["label"]))
    if absent_classes:
        raise ValueError(f"No usable images found for classes: {absent_classes}")
    return frame, dropped


def create_eda(frame: pd.DataFrame, image_dir: Path, output_dir: Path) -> None:
    """Write class-count/proportion and per-class example figures."""
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = frame["label"].value_counts().reindex(CLASS_NAMES, fill_value=0)
    percentages = counts / counts.sum() * 100

    fig, ax = plt.subplots(figsize=(13, 6))
    bars = ax.bar(CLASS_NAMES, counts.values, color="#3478a8")
    ax.set_title("Training images by class")
    ax.set_ylabel("Image count")
    ax.set_xlabel("Class")
    ax.tick_params(axis="x", labelrotation=35)
    ax.grid(axis="y", alpha=0.25)
    for bar, count, percentage in zip(bars, counts.values, percentages.values):
        ax.annotate(
            f"{count}\n{percentage:.1f}%",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8,
        )
    fig.tight_layout()
    fig.savefig(output_dir / "eda_class_distribution.png", dpi=160)
    plt.close(fig)

    # A reproducible example from every class gives a quick visual class check.
    rng = random.Random(42)
    fig, axes = plt.subplots(3, 4, figsize=(12, 9))
    for ax, class_name in zip(axes.flat, CLASS_NAMES):
        examples = frame.loc[frame["label"] == class_name, "image_id"].tolist()
        image_id = rng.choice(examples)
        with Image.open(image_dir / f"{image_id}.jpg") as image:
            ax.imshow(image.convert("RGB"))
        ax.set_title(class_name.replace("_", " "), fontsize=9)
        ax.axis("off")
    axes.flat[-1].axis("off")
    fig.suptitle("One training example per class", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_dir / "eda_class_examples.png", dpi=160)
    plt.close(fig)


class SceneDataset(Dataset):
    """Lazily load RGB images and return image tensors with integer labels."""

    def __init__(self, frame: pd.DataFrame, image_dir: Path, augment: bool = False):
        self.frame = frame.reset_index(drop=True)
        self.image_dir = image_dir
        self.augment = augment

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        row = self.frame.iloc[index]
        with Image.open(self.image_dir / f"{row.image_id}.jpg") as source:
            image = ImageOps.exif_transpose(source).convert("RGB")

        if self.augment:
            # Right-angle rotations and flips are suitable for overhead views.
            if random.random() < 0.5:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if random.random() < 0.5:
                image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            turns = random.randrange(4)
            if turns:
                image = image.rotate(90 * turns)

        array = np.asarray(image, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
        return tensor, CLASS_TO_INDEX[row.label]


def make_dataloaders(
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
    image_dir: Path,
    batch_size: int = 32,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader]:
    """Create loaders; augmentation is applied only to the training dataset."""
    train_dataset = SceneDataset(train_frame, image_dir, augment=True)
    validation_dataset = SceneDataset(validation_frame, image_dir, augment=False)
    common = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    return (
        DataLoader(train_dataset, shuffle=True, **common),
        DataLoader(validation_dataset, shuffle=False, **common),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR / "preprocessing_outputs")
    args = parser.parse_args()

    if not 0 < args.validation_size < 1:
        parser.error("--validation-size must be between 0 and 1")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    cleaned, dropped = load_and_clean_labels(LABELS_CSV, IMAGE_DIR)
    train_frame, validation_frame = train_test_split(
        cleaned,
        test_size=args.validation_size,
        random_state=args.seed,
        stratify=cleaned["label"],
    )
    train_frame = train_frame.sort_values("image_id").reset_index(drop=True)
    validation_frame = validation_frame.sort_values("image_id").reset_index(drop=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_frame.to_csv(args.output_dir / "train.csv", index=False)
    validation_frame.to_csv(args.output_dir / "validation.csv", index=False)
    create_eda(cleaned, IMAGE_DIR, args.output_dir)
    train_loader, validation_loader = make_dataloaders(
        train_frame, validation_frame, IMAGE_DIR, args.batch_size, args.num_workers
    )

    print("Cleaning summary:", dropped)
    print(f"Usable labeled images: {len(cleaned):,}")
    print("Class counts before split:")
    print(cleaned["label"].value_counts().reindex(CLASS_NAMES).to_string())
    print(f"Train: {len(train_frame):,} | validation: {len(validation_frame):,}")
    print("Split class counts:")
    split_counts = pd.DataFrame({
        "train": train_frame["label"].value_counts(),
        "validation": validation_frame["label"].value_counts(),
    }).reindex(CLASS_NAMES)
    print(split_counts.to_string())
    print(f"Train batches: {len(train_loader):,} | validation batches: {len(validation_loader):,}")
    print(f"Outputs: {args.output_dir.resolve()}")
    print("Loaders are ready (train augmentation: random horizontal/vertical flips and 90° rotations).")


if __name__ == "__main__":
    main()
