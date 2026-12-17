# FCIS 2026 NN: Top-View Scene Classification — Repository Audit Report

**Audit Date:** December 16, 2026  
**Audited Against:** `md/fcis_2026_nn_project_instructions.md`, `md/ai_agent_instructions.md` (`AGENTS.md`), `md/ai_agent_skills.md` (`skills.md`), `.agents/rules/agent_instructions_markdown.md`  
**Traversal Scope:** Inspected all `.py`, `.ipynb`, `.md`, config/setup files, and lightweight CSV metadata headers (`Data/labels.csv`, `Data/test.csv`, `Data/sample_submission.csv`, `submission*.csv`). Strictly excluded `Data/data/`, `Data/test/`, raw images (`.jpg`, `.png`), checkpoints (`.pt`, `.pth`), `.npy` arrays, and caches.

---

## 1. Executive Summary

| Audit Dimension | Status | Score / Details |
| :--- | :---: | :--- |
| **Mandatory 4 From-Scratch Models (Defined in Code)** | **PASS** | **5 / 4** genuinely distinct custom architectures defined from layer primitives |
| **Mandatory 4 From-Scratch Models (Trained & Submitted)** | **FAIL** | **1 / 4** trained, checkpointed, evaluated, and submitted (`TopViewBaselineCNN` only) |
| **Submission Format Compliance (Existing CSV)** | **PASS** | `outputs/submissions/model1_baseline/submission.csv` passes 100% of format & distribution checks |
| **Pipeline & Class-Mapping Consistency** | **FAIL** | 8/11 class indices mismatch (`src/config.py` vs. notebooks/`preprocessing.py`), split mismatch, broken paths, unexecuted/broken ResNet50 notebook |
| **Human-Style Code & Comment Compliance (`skills.md`)** | **FAIL** | 44 ASCII section banner lines, 6 AI-style docstrings, pervasive Title-Case/obvious comments, and over-engineered BFS path finder in `full_till_badr.ipynb` |
| **Overall Competition Readiness** | **NOT READY** | **50 / 100** — Strong Model #1 baseline (**98.04% val acc**), solid 4-model scaffold in `src/models.py`, but 3+ custom models remain untrained/unsubmitted and integration/style issues must be fixed |

### Mandatory 4-Model Rule Verdict
> **Defined in Code: PASS (5 / 4) | Trained & Submitted: FAIL (1 / 4)**  
> `project_instructions.md` requires every team to *"submit predictions from at least 4 neural network models built from scratch."* Five valid custom architectures exist in code (`TopViewBaselineCNN` + four models in `src/models.py`), but **only 1 (`TopViewBaselineCNN`) has actually been trained, checkpointed, evaluated, and converted into a verified `submission.csv`**. The four architectures in `src/models.py` have **zero checkpoints, zero validation metrics, and zero submissions**, and `ResNet50` is a disqualified pre-built transfer-learning model with no saved outputs or submission CSV.

---

## 2. Inventory of Existing Models

Six neural networks exist across `src/` and `notebooks/` (`main branch on github/` holds exact or CRLF-only duplicates of `notebooks/`, `src/preprocessing/`, `src/transfer_learning/`, and `outputs/submissions/model1_baseline/submission.csv`, so they are not double-counted).

| # | Model Name | File Location | From-Scratch Eligible? | Exact Params | Architectural Summary | Training & Submission Status | Detected Bugs / Weaknesses |
| :-: | :--- | :--- | :---: | ---: | :--- | :--- | :--- |
| 1 | **`TopViewBaselineCNN`** (`ConvStage` × 5) | `notebooks/from_scratch/model1_baseline/nnanddl-project-t01.ipynb` (Cell 2; duplicated in `full_till_badr.ipynb` Cell 3) | **YES (Bucket A)** — 100% primitives (`Conv2d`, `BN`, `SiLU`, `MaxPool2d`, `Dropout2d`, `AdaptiveAvg/MaxPool2d`, `Linear`) | `5,114,475` | 5-stage VGG-style plain CNN (`3→32→64→128→256→512`, two `3×3` convs/stage, 4 MaxPools `256→16`), progressive `Dropout2d(0→0.15)`, Dual Avg+Max Pool (`1024-d`), `BN1d → Drop(0.4) → Linear(384) → BN1d → SiLU → Drop(0.3) → Linear(11)`. Kaiming/trunc_normal init. | **TRAINED & SUBMITTED** — **98.00%** single-view / **98.04%** 8-view D4 TTA val acc. Checkpoint, curves, CM, and verified `submission.csv` saved. | Hardcoded Kaggle paths (`/kaggle/...`); single 80/20 split instead of 5-fold CV; weakest on `medium_residential` (89.90% recall, confused with `dense_residential`). |
| 2 | **`CustomResidualSE_CNN`** (`model1_resse`) | `src/models.py` (Lines 35–110) | **YES (Bucket A)** — 100% primitives + custom `CustomResSEBlock` & `SEBlock` | `11,637,499` | Stride-2 `3×3` stem (`3→48→64`), 4 residual stages (`64→128→256→512`, 2 blocks/stage, `1×1` projection shortcuts, `SiLU`, `Dropout2d(0.05/0.10/0.15)`), channel `SEBlock(r=8)` in every block, Dual Avg+Max Pool (`1024-d`), `LayerNorm(1024) → Drop(0.35) → Linear(256) → SiLU → Drop(0.2) → Linear(11)`. | **DEFINED ONLY (UNTRAINED)** — No checkpoint, no val metrics, no submission CSV. | No `_init_weights()`; `src/config.py` has **wrong class-index order**; `src/train.py` lacks EMA, CutMix, warmup, cooldown, grad clip, and CM/per-class logging. |
| 3 | **`MultiScaleInceptionAerialNet`** (`model2_multiscale`) | `src/models.py` (Lines 119–201) | **YES (Bucket A)** — 100% primitives + custom `MultiScaleBlock` & `SEBlock` | `1,223,963` | `5×5` stride-2 stem + MaxPool (`256→64`), 3 `MultiScaleBlock` stages (`96→192→384` ch) with 4 parallel branches (`1×1`, `1×1→3×3`, `1×1→dilated 3×3 d=2`, `AvgPool3×3→1×1`) + `1×1` fuse + `SEBlock(r=8)`, stride-2 `3×3` downsamplers (`64→16`), `GELU`, GAP + MLP (`384→192→11`). | **DEFINED ONLY (UNTRAINED)** — No checkpoint, no val metrics, no submission CSV. | Comment claims `5×5` branch, actually implements `AvgPool+1×1` + dilated `3×3`; **no residual skip connections**; **zero spatial dropout** in backbone; modest capacity (`1.22M`); no `_init_weights()`. |
| 4 | **`CustomDenseAerialNet`** (`model3_densenet`) | `src/models.py` (Lines 209–290) | **YES (Bucket A)** — 100% primitives + custom `DenseLayer`, `DenseBlock`, `TransitionLayer` | `438,203` | `3×3` stride-2 stem + MaxPool (`256→64`), 4 pre-activation dense blocks (`[4, 5, 6, 4]` layers, `growth_rate=24`, bottleneck `2×gr=48`, `ReLU`), 3 transition layers (`1×1` conv + `AvgPool2d` down to `8×8`), final `BN→ReLU→GAP→Drop(0.35)→Linear(256→11)`. | **DEFINED ONLY (UNTRAINED)** — No checkpoint, no val metrics, no submission CSV. | **Under-parameterized (`438K` params — 11.7× smaller than Model #1)**; narrow `2×gr` bottleneck (standard is `4×gr`); no attention or spatial dropout; no `_init_weights()`. |
| 5 | **`CustomConvMixerAttentionNet`** (`model4_convmixer`) | `src/models.py` (Lines 298–355) | **YES (Bucket A)** — 100% primitives + custom `ConvMixerLayer`, `SpatialAttention`, `SEBlock` | `702,317` | Isotropic patch-based ConvMixer: `8×8` stride-8 patch embedding (`256→32×32`, `dim=256`), 8 residual `7×7` depthwise + `1×1` pointwise mixer blocks (`GELU + BN`), `SpatialAttention(7×7)` + `SEBlock(r=8)`, `GAP → LayerNorm(256) → Drop(0.3) → Linear(256→11)`. | **DEFINED ONLY (UNTRAINED)** — No checkpoint, no val metrics, no submission CSV. | **Aggressive `8×8` stride-8 patch stem** blurs fine residential/car boundaries; low capacity (`702K`); no `DropPath`/dropout inside mixer blocks; no `_init_weights()`. |
| 6 | **Pretrained `ResNet50`** (`torchvision.models.resnet50`) | `src/transfer_learning/resnet50/resnet50_*.py` & `notebooks/transfer_learning/resnet50/full_till_badr.ipynb` (Cells 5–9) | **NO (Bucket B — DISQUALIFIED)** — Pre-built `torchvision.models.resnet50(weights=ResNet50_Weights.DEFAULT)` | `23,530,571` *(22.5K Stage 1 / 14.99M Stage 2)* | ImageNet-pretrained ResNet-50 with linear head (`2048→11`). Stage 1: freeze backbone, train `fc` 10 epochs (`lr=1e-3`). Stage 2: unfreeze `layer4` + `fc` 10 epochs (`lr=1e-4 / 5e-4`). | **NO SAVED OUTPUTS** — Notebook saved unexecuted; no `.pth`, no `.npz`, no `submission.csv`. | **Does not count toward 4 from-scratch models.** Standalone `.py` files cannot run (undefined globals); `full_till_badr.ipynb` crashes on Cell 3 (`NameError`); **BN stats corruption** (`model.train()` on frozen layers 1–3); no LR scheduler, AMP, label smoothing, TTA, or CSV export. |

### Architecture Diversity & Capacity Summary
The **5 custom models** represent genuinely distinct architectural families (plain VGG-style CNN, Residual + SE, Multi-Scale Dilated/Inception, DenseNet, and Isotropic Depthwise ConvMixer + Spatial/Channel Attention), varying across skip connectivity, kernel geometry (`1×1`, `3×3`, dilated `3×3`, `5×5`, `7×7` DWConv, `8×8` patches), activations (`SiLU`, `GELU`, `ReLU`), normalization (`BatchNorm`, `LayerNorm`), and pooling/head structure. The main architectural weakness is **capacity imbalance**: `CustomDenseAerialNet` (`438K`) and `CustomConvMixerAttentionNet` (`702K`) are significantly smaller than `TopViewBaselineCNN` (`5.11M`) and `CustomResidualSE_CNN` (`11.64M`) and should be scaled up before training.

---

## 3. Code Style & Pipeline Issues

### 3.1 Critical Pipeline & Data Bugs

1. **CRITICAL — Class-Index Ordering Mismatch (`src/config.py` vs. Rest of Codebase):**
   - `src/config.py` (Lines 18–30) orders `CLASSES` **alphabetically**, while `src/preprocessing/preprocessing.py`, `nnanddl-project-t01.ipynb`, `full_till_badr.ipynb`, and `skills.md` Skill 3 mandate the **`project_instructions.md` table order**.
   - **8 out of 11 indices (indices 3–10) disagree:**
     - `3`: `farmland` (`src/config.py`) vs. `medium_residential` (team canonical)
     - `4`: `forest` vs. `sparse_residential`
     - `5`: `harbor` vs. `forest`
     - `6`: `medium_residential` vs. `parking_lot`
     - `7`: `parking_lot` vs. `river`
     - `8`: `river` vs. `storage_tanks`
     - `9`: `sparse_residential` vs. `harbor`
     - `10`: `storage_tanks` vs. `farmland`
   - **Impact:** Ensembling probability arrays between `src/predict.py` and `model1_baseline` / `ResNet50` will silently scramble predictions on 8 classes.

2. **CRITICAL — Validation Split & Normalization Mismatch:**
   - Notebooks (`nnanddl-project-t01.ipynb`, `full_till_badr.ipynb`) use Ahmed's fixed **80/20 stratified holdout** (`9,180` train / `2,296` val, `seed=42`) and **train-only dataset mean/std** (`[0.3549, 0.3755, 0.3313]` / `[0.2015, 0.1855, 0.1841]`).
   - `src/dataset.py` uses **5-Fold `StratifiedKFold`** (`seed=42`) and **ImageNet mean/std** (`[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]`). Fold 0 of `StratifiedKFold` is **not** identical to `train_test_split(test_size=0.2, random_state=42)`, causing cross-pipeline leakage if OOF/val probabilities are compared or blended.

3. **HIGH — Broken Paths & Unrunnable Files:**
   - `src/preprocessing/preprocessing.py` (Line 20): `PROJECT_ROOT = Path(__file__).resolve().parent` resolves to `src/preprocessing/`, so `DATA_DIR` points to the non-existent `src/preprocessing/Data` (should be `.parents[2]`). Local `Data/preprocessing_outputs/train.csv` and `validation.csv` do not exist on disk. Its `SceneDataset` also lacks `Resize`, mean/std normalization, and `ColorJitter`.
   - `src/config.py` (Lines 5, 13): Hardcodes `r"G:\Projects\NN-DL Proj\Data"`, breaking Kaggle/Linux/teammate runs.
   - `notebooks/transfer_learning/resnet50/full_till_badr.ipynb`: Missing `CFG`, `DEVICE`, `USE_AMP`, and `OUTPUT_DIR` before Cell 3 (Cell 2 is blank) — crashes immediately with `NameError` when run top-to-bottom.
   - `src/transfer_learning/resnet50/resnet50_*.py`: Raw notebook snippets with undefined globals (`RandomD4Transform`, `SceneDataset`, `train_df`, `IMG_SIZE`, `NUM_CLASSES`, `resnet_model`, etc.) and hardcoded `/kaggle/working/...` paths.

4. **HIGH — Frozen BatchNorm Corruption in ResNet50 Pipeline:**
   - `resnet50_feature_extraction2.py` (Line 37) and `resnet50_finetuning3.py` (Line 43) call `resnet_model.train()` on the entire model while layers 1–3 (and layer 4 in Stage 1) are frozen, overwriting pretrained BatchNorm running mean/variance stats.

5. **MEDIUM — Missing Diagnostics, Weak Augmentation/TTA & CSV `dtype=str` Gaps in `src/`:**
   - `src/train.py`: No confusion matrix, no per-class `classification_report`, no training curves/history, no saved val/OOF `.npy` probs, no warmup/EMA/CutMix/cooldown/grad-clip, and noisy `train_acc` during MixUp batches (Line 67 compares mixed predictions to `y_a` only).
   - `src/dataset.py`: Missing `ImageOps.exif_transpose()`, missing `dtype=str` when reading `labels.csv` / `test.csv` (`Data/labels.csv` has `25` all-digit IDs, including `2` with leading zeros; `Data/test.csv` has `7` all-digit IDs), and `RandomAffine(degrees=15)` adds black corner padding artifacts.
   - `src/predict.py`: Uses asymmetric 4-view TTA (`orig, hflip, vflip, rot90`) instead of full 8-view lossless D4 TTA; reads `SAMPLE_SUB_CSV` without `dtype=str`; ignores `outputs/checkpoints/from_scratch/model1_baseline/model1_baseline_best.pth`.

6. **Hard-Class Diagnostic Findings (Model #1 Validation Report, `N = 2,296`, `98.04%` Overall):**
   - **Residential density (primary bottleneck):** `medium_residential` has **89.90% recall / 0.9271 F1** (20/198 missed), while `dense_residential` has **92.27% precision / 0.9451 F1** (absorbing `medium_residential`); `sparse_residential` is `0.9826` F1.
   - **Water context:** `river` has **96.85% recall / 0.9817 F1** (7/222 missed); `harbor` (`0.9954` F1) and `beach` (`0.9977` F1) are near-perfect.
   - **Other minor dips:** `forest` recall `97.37%` (`0.9840` F1), `farmland` precision `97.27%` (`0.9862` F1).

### 3.2 Human-Style Code & Comment Audit (`skills.md` Skill 1)

`md/ai_agent_skills.md` Skill 1 requires **short, lowercase, precise comments**, **no ASCII banners**, **no verbose docstrings**, **no obvious comments**, and **flat, simple PyTorch code**. Current violations across the workspace:

| File | Violation Type | Specific Examples & Lines | Cleanup Action |
| :--- | :--- | :--- | :--- |
| `src/models.py` | **ASCII banners (10 lines)**, verbose multi-line headers, AI docstring | `# ======...` on L6, L8, L30, L33, L113, L117, L204, L207, L293, L296; `# Shared Custom Building Blocks (100% Built From Scratch)` (L7); `"""Squeeze-and-Excitation channel attention built from scratch."""` (L11); uppercase `# MODEL 1..4` multi-line comments | Replace banners/docstrings with concise 1-line lowercase comments (e.g., `# se channel attention`, `# residual se block`, `# multiscale dilated cnn`). |
| `src/config.py` | Title-Case comments | `# Base directories (...)` (L4), `# Exact 11 target classes sorted alphabetically` (L17), `# Training hyperparameters` (L35) | Lowercase and shorten (`# data and output paths`, `# 11 classes in competition order`, `# training hyperparameters`). |
| `src/predict.py` | AI rubric-echo comment, Title-Case | `# Save individual model submission (satisfies 4 separate from-scratch submissions)` (L87), `# Align strictly with sample_submission.csv row order` (L93) | Replace with `# save individual model submission` and `# align row order with sample_submission`. |
| `src/transfer_learning/resnet50/resnet50_*.py` & `full_till_badr.ipynb` Cells 5–9 | **Obvious & Title-Case comments** | `# Loss Function` (L21), `# Training Settings` (L31), `# Validation` (L55/L61), `# Evaluation` (L31), `# Create DataLoaders` (L60), `# Save Final Model` (L49), `# Load Pretrained ResNet50` (L4), `# BADR` | Delete self-evident comments (`# Loss Function`, `# Training Settings`, `# Validation`); rewrite useful ones in short lowercase (`# freeze backbone for stage 1`, `# unfreeze layer4 for finetuning`). |
| `notebooks/from_scratch/model1_baseline/nnanddl-project-t01.ipynb` | **ASCII banners (18 lines)**, docstrings (2), Title-Case numbered headers | `# ------...` in Cell 1 (10 lines) & Cell 2 (8 lines); docstrings in `RandomDihedral` & `predict_probs`; `# Configuration & Reproducibility`, `# Training Loop`, `# 1. Validation Evaluation: ...` | Strip `# ---...---` bars and docstrings; use brief lowercase section tags (`# config and seed`, `# 8-view d4 tta`, `# train loop`). |
| `notebooks/transfer_learning/resnet50/full_till_badr.ipynb` | **ASCII banners (16 lines)**, docstrings (3), **over-engineered BFS path finder** | `# ===`/`# ---` in Cell 1 (8 lines) & Cell 3 (8 lines); `_bfs_find_file`, `_find_dir_with_image`, `globals().get(...)` fallback chains, `SEARCH_ROOTS`, `_train_hints`, `_test_hints`, duplicate aliases `INDEX_TO_CLASS`/`IDX_TO_CLASS` and `TopViewDataset = SceneDataset` (~100 lines just to locate 3 paths) | Strip banners/docstrings and replace the 100-line BFS directory crawler with 5 flat `Path` lines matching `nnanddl-project-t01.ipynb`. |
| `src/dataset.py`, `src/train.py`, `src/preprocessing/preprocessing.py` | **Cleanest files** | No ASCII banners, no verbose docstrings, straightforward flat PyTorch code | Keep this flat style; add only short lowercase comments where non-obvious logic (e.g., mixup/cutmix or d4 tta) is added. |

> **Policy Note:** `md/ai_agent_instructions.md` (Section 5) still mentions *"with docstrings specifying input shape, parameter count, and architectural design choices"*, which conflicts with `md/ai_agent_skills.md` (Skill 1: *"never write verbose docstrings"*). Align `md/ai_agent_instructions.md` Section 5 with `skills.md` Skill 1 so future edits stay consistently concise and human-style.

---

## 4. Submission Compliance Audit

Checked `outputs/submissions/model1_baseline/submission.csv` (`27,548` bytes, LF) and its CRLF-only duplicate `main branch on github/model1_baseline_boda/submission.csv` (`28,649` bytes, identical data) against `Data/test.csv` (`1,100` rows) and `Data/sample_submission.csv` (`1,100` rows):

| Check | Requirement | Observed (`model1_baseline/submission.csv`) | Result |
| :--- | :--- | :--- | :---: |
| Header | Exact `image_id,label` | `['image_id', 'label']` | **PASS** |
| Row Count | Exact `1,100` unique rows | `1,100` rows (`0` duplicates) | **PASS** |
| ID Match & Order | Exact match with `test.csv` & `sample_submission.csv` | Exact set match & exact row order match | **PASS** |
| No `.jpg` Suffix | `0` IDs end with `.jpg` | `0` IDs end with `.jpg` | **PASS** |
| Null / NaN Values | `0` missing predictions | `0` nulls in `image_id` or `label` | **PASS** |
| Valid Vocabulary | Exact 11 lowercase underscore class names | All 11 valid classes present, `0` invalid | **PASS** |
| Class Distribution | No mode collapse | Balanced across all 11 classes: `98` (`forest`, `harbor`) to `102` (`farmland`, `medium_residential`) | **PASS** |
| **4-Model Quota** | **≥ 4 verified from-scratch submissions** | **1 / 4 submissions exist** | **FAIL** |

---

## 5. Gap Analysis (What Is Missing)

### P0 — Mandatory Blockers (Required to Pass Competition Rules)
- [ ] **Train, evaluate, and submit ≥ 3 more from-scratch models** from `src/models.py` (`CustomResidualSE_CNN`, `MultiScaleInceptionAerialNet`, `CustomDenseAerialNet`, `CustomConvMixerAttentionNet`) to reach **4–5 / 4** verified from-scratch submissions.
- [ ] **Fix `CLASSES` order in `src/config.py`** to match the canonical team order (`baseball_field`, `beach`, `dense_residential`, `medium_residential`, `sparse_residential`, `forest`, `parking_lot`, `river`, `storage_tanks`, `harbor`, `farmland`).
- [ ] **Unify the validation split** across all models (either load Ahmed's fixed 80/20 `train.csv`/`validation.csv` everywhere, or re-run all models including `TopViewBaselineCNN` on the same 5-fold Stratified CV) so validation metrics and OOF ensembles are leak-free and comparable.

### P1 — High-Impact Pipeline, Accuracy & Style Gaps
- [ ] **Port Model #1's proven recipe into `src/train.py`, `src/dataset.py`, and `src/predict.py`:** `dtype=str` on all CSV reads, `ImageOps.exif_transpose()`, train-only dataset mean/std, lossless 8-view D4 (`RandomDihedral`) without black-border `RandomAffine`, CutMix + MixUp with 10-epoch cooldown, Linear Warmup + Cosine Annealing, Model EMA, decoupled AdamW weight decay, grad clipping (`1.0`), 55–65 epochs, and full 8-view D4 TTA.
- [ ] **Add per-class evaluation artifacts to `src/train.py`:** Save `classification_report`, confusion matrix `.png`, training curves `.png`, and val/OOF `.npy` probability arrays for every model (explicitly inspecting `medium_residential` vs. `dense_residential` and `river` vs. `beach`/`harbor`).
- [ ] **Right-size weak custom architectures in `src/models.py`:** Add `_init_weights()` to all 4 models; add residual skips + spatial dropout to `MultiScaleInceptionAerialNet`; widen `CustomDenseAerialNet` (`growth_rate=32`, `4×gr` bottleneck, ~2.5–3.5M params); replace `CustomConvMixerAttentionNet`'s `8×8` patch stem with `4×4` (or 2-layer `3×3` stride-2 stem), widen `dim=384`, and add DropPath.
- [ ] **Clean AI-style code/comment clutter (`skills.md` Skill 1):** Remove all 44 ASCII banner lines, 6 verbose docstrings, obvious/Title-Case comments, and the 100-line BFS path finder in `full_till_badr.ipynb`.
- [ ] **Build a unified validation-tuned ensemble script (`src/ensemble.py`):** Combine aligned probability matrices across all 4–5 from-scratch models (plus optional supplementary ResNet50) using weights tuned on the shared validation split.

### P2 — Portability & Repository Hygiene
- [ ] **Fix broken paths:** Replace hardcoded `G:\Projects\NN-DL Proj\Data` in `src/config.py` with relative `Path(__file__).resolve().parents[1] / "Data"` (with env-var override); fix `PROJECT_ROOT = Path(__file__).resolve().parents[2]` in `src/preprocessing/preprocessing.py` and generate local `Data/preprocessing_outputs/{train,validation}.csv`.
- [ ] **Fix supplementary `ResNet50` pipeline (optional for ensembling):** Fix `NameError` in `full_till_badr.ipynb`, keep frozen BatchNorm layers in `.eval()` mode, add Cosine LR + label smoothing + 8-view D4 TTA, save val probabilities, and label it clearly as Bucket B (non-scratch).
- [ ] **Deduplicate repo & sync docs:** Remove/archive `main branch on github/` (duplicate binaries/notebooks), update `README.md`, and align `md/ai_agent_instructions.md` Section 5 with `md/ai_agent_skills.md` Skill 1.

---

## 6. Actionable Next Steps

1. **Fix `src/config.py` and `src/preprocessing/preprocessing.py` first:** Set `CLASSES` to the canonical 11-class order, switch hardcoded Windows paths to repo-relative `Path`s, add `dtype=str` on CSV reads, and generate local `Data/preprocessing_outputs/train.csv` & `validation.csv` (`seed=42`).
2. **Clean style & upgrade `src/models.py`, `src/dataset.py`, `src/train.py`, `src/predict.py`:** Strip ASCII banners/docstrings per `skills.md`, right-size `CustomDenseAerialNet` / `CustomConvMixerAttentionNet` / `MultiScaleInceptionAerialNet`, add `_init_weights()`, and port Model #1's training recipe (D4 + CutMix/MixUp + EMA + Warmup/Cosine + 8-view D4 TTA + confusion matrix + `.npy` probability exports) into `src/`.
3. **Train all 4 custom models in `src/models.py` on the exact same split as Model #1:** Verify each model logs per-class F1 (watching `medium_residential` vs. `dense_residential`) and exports a validated individual `submission_<model>.csv` (giving **5 verified from-scratch submissions**, exceeding the 4-model minimum).
4. **Ensemble on the shared validation split:** Tune probability weights across all 5 from-scratch models (and optionally the fixed, clearly labeled Bucket B `ResNet50`) strictly on validation accuracy, then export and validate the final `submission_ensemble.csv`.
