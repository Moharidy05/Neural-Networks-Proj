# Preprocessing deliverables

This folder contains only the preprocessing contribution for the FCIS 2026 top-view scene classification project.

## Included

- `preprocessing.py`: cleans `Data/labels.csv`, checks each referenced image, reports class balance, creates a stratified 80/20 train/validation split, writes EDA figures, and defines PyTorch datasets and DataLoaders. Training batches use random horizontal/vertical flips and 90-degree rotations; validation batches are unaugmented.
- `Data/preprocessing_outputs/train.csv` and `validation.csv`: generated split manifests (seed 42).
- `Data/preprocessing_outputs/eda_class_distribution.png` and `eda_class_examples.png`: class balance and one labeled example from each class.

## Dataset setup and run

The image dataset is not included in Git. Download it separately and put the files in this layout:

```text
Data/
  labels.csv
  data/     # labeled JPEG images
  test/     # optional test JPEG images
```

Install the Python packages `torch`, `pandas`, `numpy`, `Pillow`, `scikit-learn`, and `matplotlib`, then run from the repository root:

```bash
python preprocessing.py
```

The script writes regenerated CSVs and EDA figures to `Data/preprocessing_outputs/`. The `make_dataloaders` function accepts the split DataFrames and returns the training and validation PyTorch DataLoaders.
