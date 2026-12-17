# PROJECT INSTRUCTIONS: What's Down There? Reading the Land from Above

## 1. Objective & Task Overview
Build an image classification model that analyzes overhead (aerial/satellite) imagery and classifies each image into 1 of 11 distinct land-use/place categories.

### Key Domain Challenges
- **Visual Nuances:** Familiar places appear as top-down patterns (e.g., rows of rooftops, shoreline curves, painted parking lines).
- **Fine-Grained Residential Classes:** `dense_residential`, `medium_residential`, and `sparse_residential` all contain houses, roads, and trees; differentiation relies heavily on building density and spacing.
- **Contextual Water Features:** `beach`, `river`, and `harbor` all contain water; classification depends on surrounding features (sand/waves vs. winding land channels vs. docks/boats).
- **Environmental Variance:** Images vary in lighting, season, and color balance. Models must generalize to structural features rather than overfitting to color tones.

---

## 2. Hard Constraints & Modeling Requirements
- **Minimum Model Count:** You MUST build and submit at least **4 distinct models built from scratch**.
- **Definition of "Built from Scratch":**
  - **ALLOWED:** Custom architectures where layers are explicitly defined and stacked by you (e.g., custom combinations of `Conv2D`, `BatchNorm`, `Pooling`, `Dropout`, residual blocks built manually, `Dense`/linear layers).
  - **PROHIBITED (does not count toward the 4-model requirement):** Pre-built/ready-made model classes or pretrained backbones such as `torchvision.models.resnet18`, `tf.keras.applications.ResNet50`, `timm` models, etc.
- **Permitted Techniques:** Data augmentation, custom loss functions, learning rate schedulers, regularization, and ensembling of your custom from-scratch models are encouraged.

---

## 3. Target Classes (11 Total)
Each image belongs to **exactly one** of the following classes. Use these exact strings (lowercase, with underscores):

| Class Label | Visual Description |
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

## 4. Dataset & File Structure
All images are color JPEG files formatted as `<image_id>.jpg`.

- `data/` — Directory containing training images.
- `labels.csv` — Ground truth labels for training images (columns: `image_id,label`).
- `test/` — Directory containing unlabeled test images.
- `test.csv` — List of `image_id`s to generate predictions for.
- `sample_submission.csv` — Reference template showing exact required submission formatting.

---

## 5. Evaluation Metric
- **Metric:** Multi-class Accuracy (percentage of test images labeled correctly).
- **Generalization Priority:** The public leaderboard evaluates on only a subset of `test/`, while final rankings depend on the remaining private split. Prioritize cross-validation stability and anti-overfitting techniques over chasing public leaderboard scores.

---

## 6. Submission Format & Validation Rules
Generate a CSV file matching the structure of `sample_submission.csv`:

```csv
image_id,label
00256416b908,parking_lot
002b6e26bc8f,forest
00adad8fcc5e,medium_residential
```

### Pre-Submission Checklist
1. Header must be `image_id,label`.
2. Every `image_id` from `test.csv` must appear **exactly once** (no missing or duplicate rows).
3. `image_id` values must NOT include the `.jpg` file extension.
4. All predicted labels must strictly match one of the 11 class strings listed in Section 3.
5. Ensure no `NaN`, null, or empty predictions exist.