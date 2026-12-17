# 03 — Training, Evaluation & Ensembling

## The Training Loop (`src/train.py`) Line by Line

1. **Zero Weight Decay on 1D Params (`decay_params` vs. `no_decay_params`):**
   - `AdamW` decouples weight decay (`2e-2`) from the gradient step. We apply weight decay **only** to `p.ndim >= 2` (Conv2d/Linear weight matrices) and set `weight_decay = 0.0` on `p.ndim < 2` (BatchNorm/LayerNorm scales and biases).
   - **Why:** Shrinking BatchNorm `gamma`/`beta` toward zero fights normalization and hurts convergence.
2. **Linear Warmup + Cosine Annealing LR (`SequentialLR`):**
   - Epochs 1–5 (`WARMUP_EPOCHS=5`): `LinearLR` ramps LR from `0.1 × 1.5e-3` (`1.5e-4`) up to `1.5e-3` so large random-init gradients don't destabilize early BatchNorm stats.
   - Epochs 6–60: `CosineAnnealingLR` smoothly decays LR along a cosine curve down to `MIN_LR = 1e-5`.
3. **AMP Mixed Precision + Gradient Accumulation + Gradient Clipping:**
   - `torch.amp.autocast("cuda")` runs convolutions in FP16 for speed/VRAM savings on our RTX 3050 (6.44 GB), while `GradScaler` prevents FP16 gradient underflow.
   - `--batch-size 32 --grad-accum 2` gives an effective batch size of `64` without exceeding VRAM.
   - `clip_grad_norm_(model.parameters(), max_norm=1.0)` caps sudden gradient spikes (especially from CutMix batches).
4. **Soft Cross-Entropy Loss (`soft_cross_entropy`):**
   - `make_smooth_targets` turns hard class indices into smoothed vectors (`0.95` on true class, `0.05/11` on others) so the model doesn't become overconfident.
   - `-(soft_targets * F.log_softmax(logits, dim=1)).sum(dim=1).mean()` works identically for clean smoothed labels, MixUp blends, and CutMix blends.
5. **Model EMA (`ModelEMA`, `decay=0.995`):**
   - After every optimizer step, `ema.update(model)` maintains an exponential moving average of all weights (`0.995 * old + 0.005 * new`).
   - **Why:** Averaging weights over recent steps smooths out noisy mini-batch oscillations and consistently beats raw weights in validation during mid-to-late training.
   - Every epoch, `evaluate_both()` scores **both** `model` and `ema.ema` on `val_loader` and saves whichever has higher accuracy to `best.pth`.

---

## 8-View Lossless D4 Test-Time Augmentation (`src/predict.py`)

In `predict_with_d4_tta()`, each test image tensor `(B, 3, 256, 256)` is evaluated across all **8 symmetries of a square** (the D4 dihedral group):
- 4 rotations (`0°`, `90°`, `180°`, `270°` via `torch.rot90`) of the original image.
- 4 rotations of the horizontally flipped image (`torch.flip(images, dims=(3,))`).

We run `F.softmax(model(view), dim=1)` on each view and average the 8 probability vectors (`probs_sum / 8.0`).
- **Why it helps:** Single-view inference can be sensitive to a specific orientation (e.g., a harbor pier pointing left vs. up). Averaging 8 lossless views reduces prediction variance without any extra training.
- **When single-view wins on validation:** Notice `model3_densenet` scored `98.34%` single-view vs. `98.08%` 8-TTA on `val_probs.npy`. In `src/train.py`, we compare both on validation and save whichever mode (`8-view d4 tta` or `single-view`) scored higher for `val_probs.npy`.

---

## Reading Confusion Matrices & Per-Class F1

Overall accuracy can hide weaknesses on specific classes. `save_plots_and_report()` in `src/train.py` always saves `confusion_matrix.png`, `classification_report.txt`, and `classification_report.json`, and prints our 6 hard classes:
- `medium_residential` vs. `dense_residential` vs. `sparse_residential`
- `river` vs. `beach` vs. `harbor`

For example, `model1_baseline` (`98.04%` overall) had `0.9271` F1 on `medium_residential` (`89.90%` recall) and `0.9451` F1 on `dense_residential` (`92.27%` precision) — meaning `~20` medium residential images were being misclassified mostly as dense residential.

---

## How `src/ensemble.py` Tunes Weights Without Leakage

1. `discover_models()` loads `val_probs.npy` `(2296, 11)` and `test_probs_tta.npy` `(1100, 11)` for all 5 kept models. Because all models share the **exact same `validation.csv`** and **exact same 11-class index order**, every row and column aligns 1-to-1.
2. `tune_weights()` searches non-negative weights summing to `1.0` using `10,000` Dirichlet samples (plus `5,000` sharper Dirichlet samples and coordinate-descent refinement in steps `0.05 → 0.02 → 0.01`), optimizing **strictly on `validation.csv` accuracy** (zero test-set peeking).
3. **Our real results:**
   - **4-Model From-Scratch Ensemble (`model1_baseline` + `model2_multiscale` + `model3_densenet` + `model4_convmixer`):** **`98.69%`** (matches ImageNet-pretrained `resnet50` using 100% from-scratch models!).
   - **5-Model Full Ensemble (+ `resnet50`):** **`98.87%`** (`26` errors out of `2,296` images), with `medium_residential` F1 jumping from `0.9271` → **`0.9588`** (+3.17%) and `dense_residential` F1 from `0.9451` → **`0.9712`** (+2.61%).
   - Optimal weights: `model3_densenet: 0.3362`, `resnet50: 0.2393`, `model4_convmixer: 0.2176`, `model2_multiscale: 0.1985`, `model1_baseline: 0.0083`.
4. Finally, `save_submission()` merges predictions onto `sample_submission.csv` (`dtype=str`) and runs `validate_submission()` assertions (`1,100` rows, `image_id,label`, exact order, no `.jpg`, no `NaN`s, all 11 valid class names) before writing `outputs/submissions/submission_ensemble.csv`.
