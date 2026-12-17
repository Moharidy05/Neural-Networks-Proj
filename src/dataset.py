import random
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedKFold
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from config import (
    TRAIN_IMG_DIR,
    TEST_IMG_DIR,
    LABELS_CSV,
    TRAIN_SPLIT_CSV,
    VAL_SPLIT_CSV,
    TEST_CSV,
    SAMPLE_SUB_CSV,
    CLASS_TO_IDX,
    MEAN,
    STD,
    IMG_SIZE,
    BATCH_SIZE,
    NUM_WORKERS,
    N_FOLDS,
    SEED,
)


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


# lossless 8-way d4 symmetry transform for overhead imagery
class RandomDihedral:
    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < 0.5:
            img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        k = random.randrange(4)
        if k == 1:
            img = img.transpose(Image.Transpose.ROTATE_90)
        elif k == 2:
            img = img.transpose(Image.Transpose.ROTATE_180)
        elif k == 3:
            img = img.transpose(Image.Transpose.ROTATE_270)
        return img


def get_transforms(img_size: int = IMG_SIZE):
    train_tf = transforms.Compose([
        RandomDihedral(),
        transforms.RandomApply([
            transforms.RandomResizedCrop(
                img_size,
                scale=(0.85, 1.0),
                ratio=(0.95, 1.05),
                interpolation=transforms.InterpolationMode.BICUBIC,
            )
        ], p=0.5),
        transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomApply([
            transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.12, hue=0.02)
        ], p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
        transforms.RandomErasing(p=0.15, scale=(0.02, 0.08), ratio=(0.3, 3.3)),
    ])

    val_tf = transforms.Compose([
        transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])
    return train_tf, val_tf


class AerialDataset(Dataset):
    def __init__(self, df: pd.DataFrame, img_dir: Path, transform=None, is_test: bool = False):
        self.image_ids = df["image_id"].astype(str).tolist()
        self.labels = None if is_test else [CLASS_TO_IDX[lbl] for lbl in df["label"].tolist()]
        self.img_dir = Path(img_dir)
        self.transform = transform
        self.is_test = is_test

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, idx: int):
        image_id = self.image_ids[idx]
        with Image.open(self.img_dir / f"{image_id}.jpg") as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        if self.is_test:
            return img, image_id
        return img, torch.tensor(self.labels[idx], dtype=torch.long)


# load unified 80/20 split by default, or stratified k-fold when fold is set
def load_split_frames(fold: int | None = None, n_splits: int = N_FOLDS, seed: int = SEED):
    if fold is None:
        train_df = pd.read_csv(TRAIN_SPLIT_CSV, dtype=str)
        val_df = pd.read_csv(VAL_SPLIT_CSV, dtype=str)
        return train_df, val_df

    df = pd.read_csv(LABELS_CSV, dtype=str)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    df["fold"] = -1
    for f, (_, val_idx) in enumerate(skf.split(df, df["label"])):
        df.loc[val_idx, "fold"] = f
    train_df = df[df["fold"] != fold].reset_index(drop=True)
    val_df = df[df["fold"] == fold].reset_index(drop=True)
    return train_df, val_df


def get_dataloaders(
    fold: int | None = None,
    batch_size: int = BATCH_SIZE,
    img_size: int = IMG_SIZE,
    num_workers: int = NUM_WORKERS,
    max_samples: int | None = None,
):
    train_df, val_df = load_split_frames(fold=fold)
    if max_samples is not None:
        train_df = train_df.iloc[:max_samples].reset_index(drop=True)
        val_df = val_df.iloc[:max_samples].reset_index(drop=True)

    train_tf, val_tf = get_transforms(img_size)
    train_ds = AerialDataset(train_df, TRAIN_IMG_DIR, transform=train_tf, is_test=False)
    val_ds = AerialDataset(val_df, TRAIN_IMG_DIR, transform=val_tf, is_test=False)

    pin = torch.cuda.is_available()
    persist = num_workers > 0
    drop_last = len(train_ds) >= batch_size

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=drop_last,
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=persist,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=persist,
    )
    return train_loader, val_loader, train_df, val_df


def get_test_dataloader(
    batch_size: int = BATCH_SIZE,
    img_size: int = IMG_SIZE,
    num_workers: int = NUM_WORKERS,
):
    _, val_tf = get_transforms(img_size)
    csv_path = SAMPLE_SUB_CSV if SAMPLE_SUB_CSV.exists() else TEST_CSV
    test_df = pd.read_csv(csv_path, dtype=str)[["image_id"]].copy()
    test_ds = AerialDataset(test_df, TEST_IMG_DIR, transform=val_tf, is_test=True)
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return test_loader, test_df
