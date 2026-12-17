# 00 — Overview & Study Roadmap

## What This Project Is
This repository is our solution to the **FCIS 2026 NN: Top-View Scene Classification** competition. The goal is simple to state: given a `256×256` RGB overhead (aerial or satellite) JPEG image, classify it into **1 of 11 scene classes**, evaluated on **multi-class Accuracy** (percentage of test images labeled correctly).

### The Key Numbers & Rules
- **Training set (`Data/labels.csv`):** `11,476` labeled images (`0` missing, `0` corrupt, `0` duplicates).
- **Test set (`Data/test.csv`):** `1,100` unlabeled images.
- **Validation split:** Shared stratified 80/20 split (`seed=42`) → **`9,180` train / `2,296` validation** (`Data/preprocessing_outputs/train.csv` and `validation.csv`).
- **Mandatory `>= 4` from-scratch models rule:** We must train and submit predictions from at least **4 distinct neural networks built from scratch** using primitive layers (`nn.Conv2d`, `nn.BatchNorm2d`, `nn.Linear`, etc.). Ready-made backbones (`torchvision.models.resnet50`, `timm`, `keras.applications`) **do not count** toward the 4 — they are only allowed as supplementary models.
  - **Our Bucket A (From Scratch, 4 / 4):** `model1_baseline` (`TopViewBaselineCNN`), `model2_multiscale` (`MultiScaleInceptionAerialNet`), `model3_densenet` (`CustomDenseAerialNet`), `model4_convmixer` (`CustomConvMixerAttentionNet`).
  - **Our Bucket B (Supplementary Transfer Learning):** `resnet50` (`torchvision.models.resnet50`, clearly isolated in `models/transfer_learning/resnet50/`).

---

## End-to-End Pipeline Map

Here is how data flows from raw files to our final verified submission:

```text
Data/labels.csv + Data/test.csv
   │
   ▼
src/preprocessing/preprocessing.py
   │  Cleans labels (dtype=str), verifies JPEGs, creates stratified 80/20 split
   ▼
Data/preprocessing_outputs/{train.csv, validation.csv}
   │
   ├──► src/config.py       (canonical 11-class order, MEAN/STD, hyperparams, paths)
   ├──► src/dataset.py      (AerialDataset, RandomDihedral D4, RRC, ColorJitter, RandomErasing)
   │
   ├──► src/models.py       (defines model2_multiscale, model3_densenet, model4_convmixer)
   ├──► models/from_scratch/model1_baseline/nnanddl-project-t01.ipynb  (Boda's baseline CNN)
   │
   ├──► src/train.py        (MixUp+CutMix w/ cooldown, AdamW, warmup+cosine, grad clip, EMA)
   │      └─► saves best.pth, curves.png, confusion_matrix.png, val_probs.npy, metrics.json
   │
   ├──► src/predict.py      (8-view lossless D4 TTA, validate_submission() checks)
   │      └─► saves test_probs_tta.npy & submission.csv (1,100 rows)
   │
   ├──► models/transfer_learning/resnet50/train_resnet50.py (Bucket B supplementary)
   │
   ├──► src/ensemble.py     (tunes non-negative weights on 2,296 val_probs.npy)
   │      └─► outputs/submissions/submission_ensemble.csv (98.87% val acc)
   │
   └──► src/validate_nn.py & src/generate_reports.py & running.bat
          └─► outputs/nn_validation_summary.md + PDFs in outputs/reports/ & models/
```

---

## Short Reading Order (If You're Short on Time)

1. **First (10 min):** Read this file + `04_practice_qa_and_mini_tasks.md` to lock down the high-level story and the top oral-defense questions.
2. **Second (15 min):** Read `01_data_and_preprocessing.md` so you can explain why D4 symmetry, train-only normalization, and `dtype=str` matter.
3. **Third (20 min):** Read `02_models_deep_dive.md` to understand how the 4 custom architectures differ and why we kept this exact 4-model set.
4. **Fourth (15 min):** Read `03_training_evaluation_and_ensembling.md` to trace `src/train.py`, 8-view D4 TTA in `src/predict.py`, and weight tuning in `src/ensemble.py`.
