# AGENTS.md — Repository Rules & Coding Standards

## 1. Project Context
This repository contains the codebase for **FCIS 2026 NN: Top-View Scene Classification** (11-class aerial/satellite scene classification evaluated on **Accuracy**). All project specifications and rules are defined in `project_instructions.md`.

## 2. File System & Context Safety Rules (MANDATORY)
- **Never Scan Large Directories:** Never run recursive directory listings (`ls -R`, `find`, `tree`) or file reads inside `data/` or `test/`. These folders contain thousands of high-resolution `.jpg` images (~278 MB) that will stall execution and exhaust context limits.
- **Never Read Binary Artifacts:** Do not read `.jpg`, `.jpeg`, `.png`, `.pt`, `.pth`, `.h5`, `.keras`, `.onnx`, or `.pkl` files.
- **Inspecting CSVs Safely:** When checking `labels.csv`, `test.csv`, or `submission*.csv`, inspect only the header, row count (`wc -l` or `len(df)`), unique class values, and the first/last 5 rows.

## 3. Core Competition Constraints
- **Minimum 4 From-Scratch Models:** Every team must submit at least **4 distinct models built from scratch**.
- **Strict Definition of "From Scratch":**
  - **VALID:** Architectures built by manually defining and stacking layer primitives (e.g., `nn.Conv2d`, `nn.BatchNorm2d`, `nn.ReLU`, `nn.MaxPool2d`, `nn.AdaptiveAvgPool2d`, `nn.Linear`, custom `nn.Module` residual/attention blocks, or `tf.keras.layers.*`).
  - **INVALID (Does Not Count Toward the 4):** Instantiating off-the-shelf architectures such as `torchvision.models.resnet18`, `timm.create_model(...)`, or `tf.keras.applications.ResNet50`—even if `pretrained=False` / `weights=None`.
- **Supplementary Models:** Transfer learning and pretrained backbones are permitted *in addition* to the 4 mandatory custom architectures (e.g., for ensembling or benchmarking), but must be clearly labeled as non-scratch experiments.

## 4. Engineering & ML Best Practices for This Dataset
- **Validation Strategy:** Always use a fixed random seed and a **stratified** train/validation split (e.g., 80/20 or Stratified K-Fold) so models are evaluated fairly without leaking data or overfitting to the public test leaderboard.
- **Domain-Specific Augmentations:** Overhead imagery is orientation-invariant. Training pipelines should incorporate random horizontal/vertical flips and $90^\circ / 180^\circ / 270^\circ$ rotations, alongside mild color/brightness jitter to handle seasonal and lighting variations.
- **Hard-Class Diagnostics:** Always log a confusion matrix and per-class F1/accuracy, paying special attention to:
  1. Residential density classes: `dense_residential`, `medium_residential`, `sparse_residential`
  2. Water-context classes: `beach`, `river`, `harbor`
- **Submission Integrity:** Every generated submission file must contain exact headers `image_id,label`, match all `1,100` IDs in `test.csv` without the `.jpg` extension, contain no `NaN` values, and use exact lowercase underscore-separated class names.

## 5. Code Organization Standards
- Keep model definitions modular and flat (e.g., in `src/models.py` or clean notebook cells) with short, lowercase, precise comments (no verbose docstrings or ASCII banners, per `skills.md` Skill 1).
- Ensure inference scripts load saved weights cleanly and validate submission formatting automatically before saving to disk.