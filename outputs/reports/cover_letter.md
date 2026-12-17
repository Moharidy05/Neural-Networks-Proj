# Submission Cover Letter — FCIS 2026 NN: Top-View Scene Classification

**Project:** FCIS 2026 NN — Top-View Scene Classification (11-Class Aerial/Satellite Imagery)  
**Date:** December 17, 2026  
**Compliance Tag:** `[NN] PASS` — **5 / 4** Distinct From-Scratch Models Trained, Evaluated & Submitted

---

Dear Course Instructors and Evaluators,

We are pleased to submit our completed solution for the **FCIS 2026 NN: Top-View Scene Classification** competition. Our pipeline was engineered for strict leak-free validation, architectural diversity across custom from-scratch CNNs, hard-class generalization (`medium_residential` vs. `dense_residential`, and `river` vs. `beach`/`harbor`), and one-click reproducibility via `running.bat`.

### 1. Mandatory `[NN]` Requirements Compliance
- **From-Scratch Model Quota (`5 / 4` — PASS):** We designed, trained, evaluated, and generated verified submissions for **5 genuinely distinct neural networks built 100% from layer primitives** (`Conv2d`, `BatchNorm2d`, `LayerNorm`, `MaxPool2d`, `AvgPool2d`, `Linear`, and hand-crafted SE/Residual/Multi-Scale/Dense/ConvMixer blocks):
  1. `TopViewBaselineCNN` (`model1_baseline`, `5.11M` params) — **98.04%** val accuracy (8-view D4 TTA)
  2. `CustomResidualSE_CNN` (`model1_resse`, `11.64M` params) — **98.21%** val accuracy (8-view D4 TTA)
  3. `MultiScaleInceptionAerialNet` (`model2_multiscale`, `2.71M` params) — **97.78%** val accuracy
  4. `CustomDenseAerialNet` (`model3_densenet`, `2.90M` params) — **98.34%** val accuracy *(best single from-scratch model)*
  5. `CustomConvMixerAttentionNet` (`model4_convmixer`, `2.90M` params) — **98.17%** val accuracy
- **Supplementary Transfer Learning (Bucket B):** We also trained an ImageNet-pretrained `ResNet50` (**98.69%** val accuracy, with frozen BatchNorm layers kept in `.eval()` mode), clearly separated in `models/transfer_learning/resnet50/` and excluded from the 4-model from-scratch count.

### 2. Highlight Validation & Ensemble Results (Shared 2,296-Image Split, Seed 42)
- **Best Single From-Scratch Model (`model3_densenet`):** **98.34%**
- **5-Model From-Scratch-Only Ensemble:** **98.69%** *(matches pretrained ResNet50 using 100% custom architectures)*
- **Final Calibrated 6-Model Ensemble:** **98.87%** *(only 26 errors across 2,296 validation images)*
- **Hard-Class Gains:** `medium_residential` F1 improved from `0.9271` → **0.9588** (+3.17%), `dense_residential` F1 improved from `0.9451` → **0.9712** (+2.61%), `river` F1 reached **0.9887**, and both `beach` and `harbor` reached **0.9977** F1.

### 3. Submitted Deliverables in `outputs/`
- **Validation Checklist:** `outputs/nn_validation_summary.md` (`[NN] 6/6 PASS`)
- **Verified Submissions (`1,100` rows, `image_id,label`, 0 NaNs, balanced classes):**
  - `outputs/submissions/submission_ensemble.csv` *(primary final submission)*
  - `outputs/submissions/submission_model1_baseline.csv`
  - `outputs/submissions/submission_model1_resse.csv`
  - `outputs/submissions/submission_model2_multiscale.csv`
  - `outputs/submissions/submission_model3_densenet.csv`
  - `outputs/submissions/submission_model4_convmixer.csv`
  - `outputs/submissions/submission_resnet50.csv` *(Bucket B supplementary)*
- **Checkpoints, Plots & Probabilities:** `outputs/checkpoints/*.pth`, `outputs/plots/*_{curves,confusion_matrix}.png`, `outputs/predictions/*_{val_probs,test_probs_tta}.npy`
- **Reports:** `outputs/reports/final_project_documentation.pdf`, `outputs/reports/cover_letter.pdf`, `docs/final_project_report.pdf`, plus per-model handoff PDFs inside `models/`
- **Automation:** Root `running.bat` reproduces split checks, inference, ensembling, `[NN]` validation, and PDF report generation automatically.

Sincerely,  
**FCIS 2026 NN Project Team**
