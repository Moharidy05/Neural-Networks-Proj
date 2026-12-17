# FCIS 2026 NN: Top-View Scene Classification — Project Instructions

## 1. Project Overview
Build an image classification system capable of identifying **11 distinct types of land and places** from overhead (aerial/satellite) color images.

* **Objective:** Classify each overhead JPEG image into one of 11 scene categories.
* **Key Challenges:**
  * Distinguishing subtle building density differences among the three residential classes (`dense_residential`, `medium_residential`, `sparse_residential`).
  * Differentiating water-containing scenes (`beach`, `river`, `harbor`) based on surrounding context rather than water alone.
  * Generalizing across variations in lighting, season, and color.
* **Evaluation Metric:** **Accuracy** (percentage of test images labeled correctly). Because final competition rankings are calculated on a hidden portion of the test set, prioritize model generalization over overfitting to the public leaderboard.

---

## 2. Mandatory Project Requirements

1. **At Least 4 Models Built from Scratch:** Each team must submit predictions from **at least 4 neural network models built from scratch**.
2. **Definition of "From Scratch":** A model counts as built from scratch **only** if you define its architecture and layers yourself (e.g., manually stacking convolution, pooling, normalization, and dense layers).
3. **Prohibited Shortcuts for the 4 Required Models:** Built-in or ready-made model classes—such as `torchvision.models.resnet18` or `tf.keras.applications.ResNet50`—**do not count** toward the 4 from-scratch models.
4. **Allowed Techniques:** Beyond the 4 custom architectures, you are free to use any approach you like—such as transfer learning, data augmentation, or ensembling—to maximize final accuracy.

---

## 3. Dataset Structure & Classes

The dataset (`~277.57 MB` total) is organized as follows:

* `data/` — Training images (`11.5k` color JPEG files named `<image_id>.jpg`)
* `labels.csv` — Ground-truth training labels with columns `image_id,label`
* `test/` — Unlabeled test images (`1,100` color JPEG files named `<image_id>.jpg`)
* `test.csv` — List of `image_id` values required for prediction
* `sample_submission.csv` — Reference template showing the exact submission format

### Target Classes (11 Total)

| Label | Visual Description |
| :--- | :--- |
| `baseball_field` | Diamond-shaped infields, often several side by side |
| `beach` | Sand meeting open water, sometimes with waves |
| `dense_residential` | Houses packed closely together with little space between them |
| `medium_residential` | Regularly spaced houses with yards and trees |
| `sparse_residential` | A few scattered houses surrounded by open land or trees |
| `forest` | Continuous tree cover |
| `parking_lot` | Rows of parked cars or painted parking spaces |
| `river` | A channel of water winding through the land |
| `storage_tanks` | Groups of large round tanks |
| `harbor` | Docks, piers, and boats |
| `farmland` | Cultivated fields divided into parcels |

---

## 4. Recommended Implementation Workflow

1. **Exploratory Data Analysis & Validation Split**
   * Inspect image dimensions, color channels, and class balance in `labels.csv`.
   * Create a **stratified train/validation split** (e.g., 80/20 or 5-fold cross-validation) to reliably track generalization without relying solely on the public leaderboard.
2. **Preprocessing & Data Augmentation**
   * Normalize pixel values and resize images consistently across training and inference.
   * Apply overhead-appropriate augmentations—such as random horizontal/vertical flips, 90°/180°/270° rotations, random crops, and color jitter—since aerial scenes are largely orientation-invariant and vary in lighting/season.
3. **Design & Train 4 Distinct From-Scratch Architectures**
   * Build 4 genuinely distinct custom CNNs from layer primitives (e.g., varying depth, kernel sizes, custom residual/skip connections, depthwise separable convolutions, global average pooling vs. dense heads, dropout/weight decay).
   * Evaluate per-class precision/recall and confusion matrices—paying special attention to residential density classes and water-based scenes.
4. **Ensembling & Additional Experiments (Optional)**
   * Combine probability predictions across your best custom models (and any allowed transfer-learning experiments) to boost private test-set generalization.

---

## 5. Submission Checklist

Before uploading your final CSV file, verify every requirement:

* **Header:** Exact column names `image_id,label`.
* **Completeness:** Predict every `image_id` from `test.csv` (`1,100` rows) **exactly once**.
* **ID Format:** Use the image's filename **without** the `.jpg` extension (e.g., `00256416b908`).
* **Label Formatting:** Use exact lowercase class names with underscores matching the table above (e.g., `parking_lot`, `medium_residential`).
* **Model Quota:** Confirm your team has submitted at least **4 distinct models built from scratch**.

### Example Submission Format (`submission.csv`)
```csv
image_id,label
00256416b908,parking_lot
002b6e26bc8f,forest
00adad8fcc5e,medium_residential
```