
# BADR
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms, models
from torchvision.models import ResNet50_Weights
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


resnet_train_tf = transforms.Compose([
    RandomD4Transform(),
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.80, 1.00), ratio=(0.90, 1.10)),
    transforms.ColorJitter(
        brightness=0.15,
        contrast=0.15,
        saturation=0.15,
        hue=0.03
    ),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    transforms.RandomErasing(p=0.15, scale=(0.02, 0.12))
])

resnet_eval_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
])


resnet_train_dataset = SceneDataset(
    train_df, IMAGE_DIR, transform=resnet_train_tf
)

resnet_val_dataset = SceneDataset(
    val_df, IMAGE_DIR, transform=resnet_eval_tf
)

resnet_test_dataset = SceneDataset(
    test_df, TEST_DIR, transform=resnet_eval_tf, is_test=True
)

resnet_train_loader = DataLoader(
    resnet_train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    drop_last=True,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available()
)

resnet_val_loader = DataLoader(
    resnet_val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available()
)

resnet_test_loader = DataLoader(
    resnet_test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available()
)

print("ResNet50 DataLoaders Ready!")
print("Train:", len(resnet_train_dataset))
print("Validation:", len(resnet_val_dataset))
print("Test:", len(resnet_test_dataset))
