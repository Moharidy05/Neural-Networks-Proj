# 01 — Data, Preprocessing & Augmentations

## The 11 Classes & Why Some Pairs Are Hard
Our dataset has `11,476` training images across 11 classes, fairly balanced (`919` `baseball_field` up to `1,110` `river` — a `1.21×` ratio). Most classes have obvious signatures (diamond infields in `baseball_field`, round `storage_tanks`, rows of cars in `parking_lot`). Two groups cause almost all real errors:

1. **Residential Density (`dense_residential` vs. `medium_residential` vs. `sparse_residential`):**
   - All three contain rooftops, driveways, lawns, and trees. The difference is **spacing and density**.
   - `medium_residential` sits in the middle, so a slightly crowded medium neighborhood looks like `dense_residential`, and a spread-out one looks like `sparse_residential`. That is why `medium_residential` is consistently our lowest-recall class across every model.
2. **Water Context (`river` vs. `beach` vs. `harbor`):**
   - All three contain large blue/green water regions. A model cannot just detect "water"; it has to look at **surrounding context**: sand + waves (`beach`), docks + boats (`harbor`), or a winding channel cutting through land/trees (`river`).

---

## Stratified 80/20 Split, Class Ordering & `dtype=str`

### 1. Canonical Class-Index Ordering (`src/config.py`)
Every model outputs 11 logits `(B, 11)`. Index `3` must mean the **exact same class** in every script, notebook, and `.npy` probability file.
- Our canonical order in `src/config.py` (`CLASSES`) matches `src/preprocessing/preprocessing.py` and `nnanddl-project-t01.ipynb`:
  `0: baseball_field`, `1: beach`, `2: dense_residential`, `3: medium_residential`, `4: sparse_residential`, `5: forest`, `6: parking_lot`, `7: river`, `8: storage_tanks`, `9: harbor`, `10: farmland`.
- **What breaks if they don't match:** Earlier in the project, `src/config.py` sorted `CLASSES` alphabetically (`3: farmland`, `10: storage_tanks`), which scrambled 8 out of 11 indices when blending `.npy` files. Fixing `CLASSES` in `src/config.py` made every model's `val_probs.npy` and `test_probs_tta.npy` 100% compatible.

### 2. The `dtype=str` CSV Safeguard
`Data/labels.csv` has `25` `image_id`s made purely of digits, including `2` with leading zeros (e.g., `001234567890`). `Data/test.csv` has `7` all-digit IDs.
- **What breaks without `dtype=str`:** `pandas.read_csv()` silently parses all-digit IDs as integers, stripping leading zeros (`"0012..."` becomes `12...`), which causes `FileNotFoundError` when opening `<image_id>.jpg` or row mismatches in `submission.csv`.
- **Our fix:** Every `pd.read_csv(...)` call in `src/preprocessing/preprocessing.py`, `src/dataset.py`, `src/predict.py`, `src/ensemble.py`, and `src/validate_nn.py` passes `dtype=str`.

### 3. Shared Stratified 80/20 Split (`seed=42`)
`src/preprocessing/preprocessing.py` (`load_and_clean_labels` + `train_test_split(..., test_size=0.2, random_state=42, stratify=cleaned["label"])`) writes `Data/preprocessing_outputs/train.csv` (`9,180` rows) and `validation.csv` (`2,296` rows).
- **Why stratified:** Guarantees every class keeps its exact 80/20 proportion in validation.
- **Why shared:** All 4 from-scratch models + `resnet50` train on the exact same `9,180` images and evaluate on the exact same `2,296` images. Zero leakage, and `ensemble.py` can compare and blend `val_probs.npy` apples-to-apples.

### 4. Train-Only Normalization (`MEAN` and `STD` in `src/config.py`)
In `nnanddl-project-t01.ipynb`, channel mean and std were computed **only on the `9,180` training images**:
- `MEAN = [0.3549, 0.3755, 0.3313]`, `STD = [0.2015, 0.1855, 0.1841]`.
- **Why:** Subtracting mean and dividing by std centers pixel values around `0` with unit variance so gradients stay well-scaled from epoch 1. Computing them on `train_df` only (not `validation.csv` or `test.csv`) prevents distribution leakage. *(Note: `resnet50` uses ImageNet `MEAN=[0.485, 0.456, 0.406]`, `STD=[0.229, 0.224, 0.225]` because its pretrained weights expect ImageNet scaling.)*

---

## Overhead-Specific Augmentations (`src/dataset.py`)

In `AerialDataset.__getitem__`, we first run `ImageOps.exif_transpose(img).convert("RGB")` so any camera orientation metadata is applied cleanly, then run `train_tf`:

1. **`RandomDihedral()` (Lossless D4 Symmetry):**
   - Randomly flips horizontally (`p=0.5`) and rotates by `0°`, `90°`, `180°`, or `270°`.
   - **Why for aerial images:** Looking straight down from above, "north" is arbitrary — a rotated `harbor` or `parking_lot` is still the exact same class. Unlike arbitrary-angle `RandomAffine(15)`, exact 90° rotations introduce **zero black border padding** and **zero interpolation blur**.
2. **`RandomResizedCrop(256, scale=(0.85, 1.0), ratio=(0.95, 1.05))` (`p=0.5`):**
   - Gently zooms in up to 15% with near-square aspect ratio, then bicubic-resizes to `256×256`.
   - **What breaks if `scale` is too aggressive (e.g., `0.2`):** Cropping 20% of a `medium_residential` yard can make it look like `dense_residential` (rooftop only) or `forest` (trees only). Keeping `scale=(0.85, 1.0)` preserves scene context.
3. **`ColorJitter(brightness=0.12, contrast=0.12, saturation=0.12, hue=0.02)` (`p=0.5`):**
   - Simulates lighting/seasonal shifts so models don't memorize color tone. Mild `hue=0.02` avoids turning green `forest` into unnatural colors or blue `river` into mud.
4. **`RandomErasing(p=0.15, scale=(0.02, 0.08))`:**
   - Randomly masks a small patch (2%–8% of image area) on the normalized tensor, forcing the CNN to use multiple parts of the scene instead of one shortcut cue (e.g., one boat in `harbor`).
5. **MixUp (`alpha=0.2`) & CutMix (`alpha=0.8`) + 10-Epoch Cooldown (`src/train.py`):**
   - During the first 50 epochs (`p=0.5`), `apply_mixup_cutmix` either blends two images pixel-by-pixel (MixUp) or pastes a rectangular patch from image B onto image A (CutMix), and blends their smoothed one-hot labels proportionally (`lam * targets + (1 - lam) * targets[perm]`).
   - **Why cool down for the final 10 epochs (`epoch > epochs - 10`):** MixUp/CutMix create synthetic images that never appear at test time. Turning `active_mix_prob = 0.0` for the last 10 epochs lets BatchNorm running stats and final decision boundaries settle on clean, unmixed overhead images — you can see validation accuracy jump cleanly at epoch 51 in our training logs.
