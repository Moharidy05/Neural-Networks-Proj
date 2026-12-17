# skills.md — ai agent skills & coding style

## skill 1: human-style code & commenting (mandatory for all edits)
when writing or editing any `.py` or `.ipynb` code in this repo, match the team's natural student coding style instead of bloated "senior-engineer" or ai-generated boilerplate:
- **comments:** write all comments in lowercase, short, precise, and informative (e.g., `# load train labels`, `# freeze backbone for stage 1`, `# 8-view d4 tta`).
- **no ai-looking comments:** never write verbose docstrings, ascii section banners (`# ===...===`), step-by-step essays, or obvious comments like `# import necessary libraries` or `# initialize model`.
- **keep code simple and readable:** write flat, straightforward pytorch code that anyone on the team can read and modify easily. avoid over-engineered abstractions, metaclasses, deep factory patterns, or unnecessary wrappers.
- **match existing repo style:** keep variable names, folder layouts, and training loops consistent with `src/` and `notebooks/` (simple `Dataset`, plain `DataLoader`, clear `for epoch in range(...)` loops).
- **only add what is needed:** do not refactor working code just to make it look "enterprise"; fix the exact bug or add the exact feature requested.

## skill 2: safe codebase discovery
- inspect only `.py`, `.ipynb`, `.md`, config files, and csv headers/counts (`labels.csv`, `test.csv`, `sample_submission.csv`, `submission*.csv`).
- never list, scan, or open `data/`, `test/`, `.jpg`, `.png`, `.pth`, `.pt`, or `.npy` files.
- always pass `dtype=str` when reading csvs with pandas so numeric `image_id`s keep leading zeros.

## skill 3: from-scratch model compliance check
- verify that at least **4 distinct models** are built purely from primitive layers (`nn.Conv2d`, `nn.BatchNorm2d`, `nn.ReLU`/`SiLU`/`GELU`, `nn.MaxPool2d`, `nn.AdaptiveAvgPool2d`, `nn.Linear`, custom residual/se/dense/convmixer blocks).
- flag any `torchvision.models.*`, `timm.*`, or `tf.keras.applications.*` model as supplementary transfer learning (does not count toward the 4 from-scratch quota).
- check that all models use the exact same 11-class label order (`baseball_field`, `beach`, `dense_residential`, `medium_residential`, `sparse_residential`, `forest`, `parking_lot`, `river`, `storage_tanks`, `harbor`, `farmland`) and the same stratified validation split.

## skill 4: submission & evaluation verification
- verify every `submission*.csv` has exact header `image_id,label`, `1,100` rows matching `test.csv` in order, no `.jpg` suffix, no `NaN`s, and only valid lowercase class names.
- check per-class f1/recall and confusion matrices, paying special attention to `medium_residential` vs `dense_residential` and `river` vs `beach`/`harbor`.