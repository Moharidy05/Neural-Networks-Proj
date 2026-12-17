# [NN] Validation & Compliance Summary

**Overall Status:** `[NN] PASS` (6/6 checks passed)

## [NN] Mandatory Requirement Checklist

- [x] `[NN]` **from_scratch_quota** (PASS): 5/4 required custom models trained, evaluated, and exported (model1_baseline, model1_resse, model2_multiscale, model3_densenet, model4_convmixer); resnet50 isolated as Bucket B
- [x] `[NN]` **class_order_consistency** (PASS): exact 11-class competition order matched across config.py, preprocessing.py, notebooks, and predictions
- [x] `[NN]` **shared_split_and_normalization** (PASS): train=9180, val=2296, overlap=0, leading_zero_str_ids=2, MEAN=[0.3549, 0.3755, 0.3313], STD=[0.2015, 0.1855, 0.1841]
- [x] `[NN]` **submission_compliance** (PASS): 7/7 CSVs validated against test.csv and sample_submission.csv
- [x] `[NN]` **hard_class_and_ensemble** (PASS): 5-model from-scratch ensemble=98.69%, 6-model ensemble=98.87% | medium_res F1=0.9588, dense_res F1=0.9712, river F1=0.9887
- [x] `[NN]` **code_style_and_ast** (PASS): 10 .py + 2 .ipynb files clean (0 syntax errors, 0 banners, 0 docstrings, 0 uppercase comments)

## [NN] Model Performance Summary (Shared 2,296-Image Validation Split)

| Tag | Model | Bucket | Params | 1-View Val | 8-View D4 TTA | `medium_res` F1 | `dense_res` F1 | `river` F1 |
| :--- | :--- | :--- | ---: | :---: | :---: | :---: | :---: | :---: |
| `[NN]` | `model1_baseline` | from_scratch | 5,114,475 | 98.00% | 98.04% | 0.9271 | 0.9451 | 0.9817 |
| `[NN]` | `model1_resse` | from_scratch | 11,637,499 | 98.13% | 98.21% | 0.9504 | 0.9626 | 0.9655 |
| `[NN]` | `model2_multiscale` | from_scratch | 2,710,603 | 97.78% | 97.69% | 0.9457 | 0.9532 | 0.9638 |
| `[NN]` | `model3_densenet` | from_scratch | 2,897,835 | 98.34% | 98.08% | 0.9455 | 0.9600 | 0.9887 |
| `[NN]` | `model4_convmixer` | from_scratch | 2,904,685 | 98.17% | 98.17% | 0.9396 | 0.9605 | 0.9667 |
| `[NN]` | `resnet50` | transfer_learning | 23,530,571 | 98.69% | 98.69% | 0.9487 | 0.9690 | 0.9887 |
| `[NN]` | `ensemble (5 from-scratch)` | from_scratch_only | - | - | **98.69%** | - | - | - |
| `[NN]` | `ensemble (6 full blend)` | calibrated_blend | - | - | **98.87%** | **0.9588** | **0.9712** | **0.9887** |

## [NN] Verified Submissions (`outputs/submissions/`)

- `[NN]` submission_model1_baseline.csv: PASS (1100 rows, class range 98-102)
- `[NN]` submission_model1_resse.csv: PASS (1100 rows, class range 96-103)
- `[NN]` submission_model2_multiscale.csv: PASS (1100 rows, class range 97-103)
- `[NN]` submission_model3_densenet.csv: PASS (1100 rows, class range 96-107)
- `[NN]` submission_model4_convmixer.csv: PASS (1100 rows, class range 97-103)
- `[NN]` submission_resnet50.csv: PASS (1100 rows, class range 97-102)
- `[NN]` submission_ensemble.csv: PASS (1100 rows, class range 97-102)
