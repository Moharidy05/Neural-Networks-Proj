import os
from pathlib import Path
import torch

# repo, data, and model directories
ROOT_DIR = Path(os.getenv("PROJECT_ROOT", Path(__file__).resolve().parents[1]))
BASE_DATA_DIR = Path(os.getenv("DATA_DIR", ROOT_DIR / "Data"))
TRAIN_IMG_DIR = BASE_DATA_DIR / "data"
TEST_IMG_DIR = BASE_DATA_DIR / "test"

LABELS_CSV = BASE_DATA_DIR / "labels.csv"
TEST_CSV = BASE_DATA_DIR / "test.csv"
SAMPLE_SUB_CSV = BASE_DATA_DIR / "sample_submission.csv"

SPLIT_DIR = BASE_DATA_DIR / "preprocessing_outputs"
TRAIN_SPLIT_CSV = SPLIT_DIR / "train.csv"
VAL_SPLIT_CSV = SPLIT_DIR / "validation.csv"

MODELS_DIR = Path(os.getenv("MODELS_DIR", ROOT_DIR / "models"))
FROM_SCRATCH_DIR = MODELS_DIR / "from_scratch"
TRANSFER_DIR = MODELS_DIR / "transfer_learning"

OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", ROOT_DIR / "outputs"))
OUTPUT_CKPT_DIR = OUTPUT_DIR / "checkpoints"
OUTPUT_PLOTS_DIR = OUTPUT_DIR / "plots"
OUTPUT_PRED_DIR = OUTPUT_DIR / "predictions"
SUBMISSION_DIR = OUTPUT_DIR / "submissions"
OUTPUT_REPORTS_DIR = OUTPUT_DIR / "reports"

# 11 classes in canonical competition order
CLASSES = [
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
NUM_CLASSES = len(CLASSES)
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_CLASS = {i: c for i, c in enumerate(CLASSES)}

# train-only rgb channel stats
MEAN = [0.3549, 0.3755, 0.3313]
STD = [0.2015, 0.1855, 0.1841]

# training hyperparameters
SEED = 42
N_FOLDS = 5
IMG_SIZE = 256
BATCH_SIZE = 32
NUM_WORKERS = 4
EPOCHS = 60
WARMUP_EPOCHS = 5
COOLDOWN_EPOCHS = 10
LEARNING_RATE = 1.5e-3
MIN_LR = 1e-5
WEIGHT_DECAY = 2e-2
LABEL_SMOOTHING = 0.05
MIX_PROB = 0.5
MIXUP_ALPHA = 0.2
CUTMIX_ALPHA = 0.8
EMA_DECAY = 0.995
GRAD_CLIP = 1.0

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
