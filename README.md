# FCIS 2026 NN: Top-View Scene Classification

11-class aerial/satellite scene classification evaluated by multi-class Accuracy (`11,476` train / `1,100` test, unified stratified 80/20 split `seed=42`).

## `[NN]` Model Lineup (4 / 4 From-Scratch + 1 Supplementary Bucket B)

| Model | Owner / Role | Bucket | Params | 1-View Val | 8-View D4 TTA | `medium_res` F1 | `dense_res` F1 |
| :--- | :--- | :--- | ---: | :---: | :---: | :---: | :---: |
| `model1_baseline` (`TopViewBaselineCNN`) | Boda (VGG-style plain CNN) | **From Scratch (A)** | `5,114,475` | `98.00%` | `98.04%` | `0.9271` | `0.9451` |
| `model2_multiscale` (`MultiScaleInceptionAerialNet`) | Multi-scale dilated CNN | **From Scratch (A)** | `2,710,603` | `97.78%` | `97.69%` | `0.9457` | `0.9532` |
| `model3_densenet` (`CustomDenseAerialNet`) | DenseNet (6, 8, 12, 8) | **From Scratch (A)** | `2,897,835` | `98.34%` | `98.08%` | `0.9455` | `0.9600` |
| `model4_convmixer` (`CustomConvMixerAttentionNet`) | Isotropic ConvMixer + Attn | **From Scratch (A)** | `2,904,685` | `98.17%` | `98.17%` | `0.9396` | `0.9605` |
| `resnet50` (`torchvision.models.resnet50`) | Badr (Transfer Learning) | **Supplementary (B)** | `23,530,571` | `98.69%` | `98.69%` | `0.9487` | `0.9690` |
| **Ensemble (4 From-Scratch)** | Calibrated blend (A only) | **From Scratch Only** | — | — | **`98.69%`** | — | — |
| **Ensemble (5 All)** | Calibrated blend (A + B) | **Final Submission** | — | — | **`98.87%`** | **`0.9588`** | **`0.9712`** |

## Quick Run (Windows)

```bat
running.bat
```

- `running.bat` verifies the split, runs calibrated ensembling (`src/ensemble.py`), executes all `[NN]` validation checks (`src/validate_nn.py`), and regenerates all reports (`src/generate_reports.py`).
- Use `running.bat --predict` to re-run 8-view D4 TTA inference, or `running.bat --train` to retrain `model2_multiscale`, `model3_densenet`, and `model4_convmixer` from scratch.

## Key Deliverables

- `outputs/submissions/submission_ensemble.csv` — Final verified `1,100`-row ensemble submission
- `outputs/submissions/submission_<model>.csv` — Verified individual submissions for all 5 models
- `outputs/nn_validation_summary.md` — `[NN]` compliance checklist (`6/6 PASS`)
- `outputs/reports/final_project_documentation.pdf` & `outputs/reports/cover_letter.pdf`
- `models/from_scratch/<model>/` & `models/transfer_learning/resnet50/` — Self-contained folders with notebooks, plots, metrics, and per-model handoff PDFs
