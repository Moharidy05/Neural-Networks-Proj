# 04 — Practice Oral-Defense Q&A & Mini-Tasks

## 18 Realistic Viva / Oral-Defense Questions & Strong Answers

### 1. *Did you satisfy the mandatory `>= 4` from-scratch models rule? Which models count?*
Yes — **4 / 4**. All 4 models in `models/from_scratch/` (`model1_baseline` / `TopViewBaselineCNN`, `model2_multiscale` / `MultiScaleInceptionAerialNet`, `model3_densenet` / `CustomDenseAerialNet`, and `model4_convmixer` / `CustomConvMixerAttentionNet`) are built strictly from primitive PyTorch layers (`Conv2d`, `BatchNorm2d`, `LayerNorm`, `MaxPool2d`, `AvgPool2d`, `Linear`, and custom blocks). Each has its own checkpoint, validation metrics, and verified `submission_<model>.csv`.

### 2. *Why didn't you count `ResNet50` toward the 4 models?*
Because `project_instructions.md` explicitly prohibits off-the-shelf model classes like `torchvision.models.resnet50` from counting toward the 4 from-scratch models — even if `weights=None`. We isolated `resnet50` in `models/transfer_learning/resnet50/` as a clearly labeled **Bucket B supplementary** model.

### 3. *How do you know your 4 custom models aren't just copies of each other?*
Each uses a different architectural paradigm: (1) plain `3×3` VGG-style convs (`model1_baseline`, `5.11M`), (2) 4-branch multi-scale `1×1`/`3×3`/dilated `3×3` + SE + residual skips (`model2_multiscale`, `2.71M`), (3) pre-activation DenseNet concatenation (`model3_densenet`, `2.90M`), and (4) isotropic `32×32` `7×7` depthwise ConvMixer + SpatialAttention + SE (`model4_convmixer`, `2.90M`). Every custom model receives non-zero weight in the 4-model ensemble (`98.69%`, beating every single custom model).

### 4. *How did you prevent data leakage?*
Three ways: (1) `src/preprocessing/preprocessing.py` creates one fixed stratified 80/20 split (`seed=42`, `0` overlapping IDs) used by every model; (2) RGB channel `MEAN` and `STD` were computed strictly on the `9,180` training images; (3) `train_tf` augmentations (D4, RRC, ColorJitter, CutMix/MixUp) run only on `train_loader`, never on `val_loader` or `test_loader`, and ensemble weights are tuned strictly on `validation.csv`.

### 5. *Why is `medium_residential` your hardest class, and how did you improve it?*
`medium_residential` sits visually between `dense_residential` and `sparse_residential` — all three share houses, trees, and roads, differing only in building spacing. `model1_baseline` (`3×3` plain convs) scored `0.9271` F1 (`89.90%` recall). Adding multi-scale dilated context (`model2_multiscale`: `0.9457`) and dense feature reuse (`model3_densenet`: `0.9455`), then ensembling, lifted `medium_residential` F1 to **`0.9588`** (+3.17%) and `dense_residential` F1 to **`0.9712`** (+2.61%).

### 6. *What happens if class indices don't match between two scripts?*
Silent catastrophic corruption during ensembling. Earlier in the project, `src/config.py` sorted `CLASSES` alphabetically while `preprocessing.py` and the notebooks used the competition table order — causing 8 out of 11 indices (3–10) to disagree. We unified `CLASSES` in `src/config.py` and added an automated check in `src/validate_nn.py` (`class_order_consistency`).

### 7. *Why did you pass `dtype=str` on every `pd.read_csv()` call?*
`Data/labels.csv` has `25` all-digit `image_id`s (2 with leading zeros) and `Data/test.csv` has `7` all-digit IDs. Without `dtype=str`, pandas parses them as integers and strips leading zeros, breaking image file lookups and `submission.csv` ID matching.

### 8. *Why use D4 dihedral flips/rotations instead of `RandomAffine(degrees=15)`?*
Overhead imagery is orientation-invariant, and D4 symmetries (`flip` + `0°/90°/180°/270°` rotations) are **lossless** — no pixel interpolation blur and no artificial black corner borders that `RandomAffine(15)` introduces.

### 9. *Why do you turn off MixUp and CutMix for the last 10 epochs (cooldown)?*
MixUp and CutMix create blended/patched images that don't exist in validation or test. Turning `active_mix_prob = 0.0` for the final 10 epochs lets BatchNorm running stats and classifier margins calibrate on clean, natural overhead images.

### 10. *What does `Dropout2d` do differently from `Dropout`?*
`Dropout` zeros random individual pixels, which neighboring pixels in a feature map can easily reconstruct. `Dropout2d` drops **entire 2D feature channels**, forcing the CNN to learn redundant representations across channels.

### 11. *Why set `weight_decay=0.0` on 1D parameters in `AdamW`?*
1D parameters are BatchNorm/LayerNorm weights (`gamma`), biases (`beta`), and Linear biases. Decaying `gamma` toward 0 fights normalization and destabilizes training.

### 12. *How does `ModelEMA` help, and how do you avoid using a bad EMA early on?*
`ModelEMA` keeps a smoothed moving average (`decay=0.995`) of weights across steps, reducing mini-batch noise. Early in training (epochs 1–5), EMA lags behind fast-changing random weights (`~10%` acc), so `src/train.py` evaluates **both** raw `model` and `ema.ema` every epoch and saves whichever scores higher.

### 13. *What bug did you fix in `ResNet50` fine-tuning?*
When backbone layers are frozen (`requires_grad=False`), calling `model.train()` still updates their `BatchNorm2d` running mean/variance during forward passes, corrupting ImageNet stats. In `train_resnet50.py`, we call `model.eval()` and only put unfrozen blocks (`fc` in Stage 1; `layer3`, `layer4`, `fc` in Stage 2) into `.train()`.

### 14. *Why did you change `model4_convmixer`'s stem from `64×64` to `32×32`?*
Running 10 `7×7` depthwise blocks at `64×64` required `7.42 GB` VRAM at `bs=32` (exceeding our 6.44 GB RTX 3050) and took `424s/epoch`. A 3-layer `3×3` stride-2 stem (`32×32`) reduced VRAM to `2.36 GB` and sped up training `3.5×` while reaching `98.17%` val accuracy.

### 15. *Why did `model1_resse` get removed during cleanup?*
We had 5 from-scratch models (`model1_baseline` + 4 in `src/models.py`), and `model1_resse` overlapped with both `model1_baseline` and `resnet50` (getting only `0.0031` weight in the 6-model ensemble). Keeping `model1_baseline` + `model2_multiscale` + `model3_densenet` + `model4_convmixer` gives exact `4 / 4` compliance and the exact same `98.69%` from-scratch / `98.87%` full ensemble accuracy.

### 16. *Why did `model3_densenet` score higher single-view (`98.34%`) than 8-TTA (`98.08%`)?*
TTA averages 8 rotated/flipped views, which usually helps but can slightly smooth sharp confidence on certain classes. That is why `src/train.py` measures both on validation and keeps the better mode, while `src/predict.py` uses 8-view D4 TTA for test variance reduction.

### 17. *How do you guarantee `submission_ensemble.csv` cannot fail competition formatting?*
`save_submission()` in `src/predict.py` merges predictions onto `sample_submission.csv` (`dtype=str`) and asserts: exact header `["image_id", "label"]`, exact `1,100` unique rows matching `test.csv` and `sample_submission.csv` order, zero `.jpg` suffixes, zero `NaN`s, and all labels in the 11-class `CLASSES` set.

### 18. *How can someone reproduce all checks and reports on Windows?*
Run `running.bat` from the repo root. It auto-detects the PyTorch environment, verifies the 80/20 split, runs `src/ensemble.py`, runs all 6 `[NN]` checks in `src/validate_nn.py`, and regenerates `outputs/reports/final_project_documentation.pdf`, `cover_letter.pdf`, and all handoff PDFs.

---

## 5 Hands-On Mini-Tasks to Practice Locally

1. **Trace tensor shapes through a model (`src/models.py`):**
   ```powershell
   C:\Anaconda\python.exe -c "import sys, torch; sys.path.insert(0,'src'); from models import build_model; m=build_model('model2_multiscale',11).eval(); x=torch.randn(1,3,256,256); print('stem:', m.stem(x).shape, 'out:', m(x).shape)"
   ```
2. **Inspect the top confused class pairs from `val_probs.npy`:**
   ```powershell
   C:\Anaconda\python.exe -c "import sys, numpy as np, pandas as pd; sys.path.insert(0,'src'); import config as cfg; va=pd.read_csv(cfg.VAL_SPLIT_CSV,dtype=str); y=[cfg.CLASS_TO_IDX[l] for l in va['label']]; p=np.load('outputs/predictions/model1_baseline_val_probs.npy').argmax(1); pairs=[(cfg.CLASSES[a],cfg.CLASSES[b]) for a,b in zip(y,p) if a!=b]; print('Total errors:', len(pairs), pd.Series(pairs).value_counts().head(5).to_dict())"
   ```
3. **Compare 4-model from-scratch ensemble vs. 5-model full ensemble (`src/ensemble.py`):**
   Run `C:\Anaconda\python.exe src\ensemble.py` and observe how `4-model from-scratch` (`98.69%`) compares to `5-model full` (`98.87%`) and how weights shift.
4. **Run the full `[NN]` automated compliance suite:**
   Run `C:\Anaconda\python.exe src\validate_nn.py` and inspect `outputs/nn_validation_summary.md`.
5. **Test `running.bat` end-to-end:**
   Run `cmd /c running.bat --no-pause` and watch each stage execute from split check → ensemble → `[NN]` validation → PDF generation.
