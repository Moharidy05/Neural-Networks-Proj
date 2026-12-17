# 02 — Kept Models Deep Dive

We kept **4 distinct from-scratch architectures** (satisfying the mandatory `>= 4` custom model rule) plus **1 supplementary transfer-learning model** (`resnet50`, Bucket B). Why these exact 4 custom models? Because each uses a **different inductive bias** (plain stacked `3×3` convs, parallel multi-scale dilated branches, dense feature reuse, and large-kernel isotropic mixing + spatial attention). When ensembled, their errors don't overlap.

*(Earlier we also prototyped `model1_resse`, a 11.6M-param ResNet+SE from scratch, but removed it as redundant because Boda already built `model1_baseline` and Badr's `resnet50` already covers ResNet inductive bias. Dropping it kept our 4-model from-scratch ensemble at the exact same `98.69%` and full ensemble at `98.87%`.)*

---

## 1. `model1_baseline` — `TopViewBaselineCNN` (Bucket A, Boda)
**Location:** `models/from_scratch/model1_baseline/nnanddl-project-t01.ipynb` | **Params:** `5,114,475` | **Val Acc:** `98.00%` (1-view), **`98.04%`** (8-TTA)

- **Core idea (2 sentences):** A clean VGG-style 5-stage CNN that doubles channels (`32→64→128→256→512`) while halving spatial size with `MaxPool2d`, using `SiLU` activations and progressive `Dropout2d`. Instead of flattening a huge feature map, it concatenates Global Average Pooling and Global Max Pooling (`1024-d`) before a regularized 2-layer MLP head.
- **Tensor shape flow:**
  `(B, 3, 256, 256)` → `ConvStage1` `(B, 32, 128, 128)` → `ConvStage2` `(B, 64, 64, 64)` → `ConvStage3 (+Drop2d 0.05)` `(B, 128, 32, 32)` → `ConvStage4 (+Drop2d 0.10)` `(B, 256, 16, 16)` → `ConvStage5 (no pool, +Drop2d 0.15)` `(B, 512, 16, 16)` → `Concat(GAP, GMP)` `(B, 1024)` → `BN1d → Drop(0.4) → Linear(384) → BN1d-SiLU → Drop(0.3) → Linear(11)` → `(B, 11)`.
- **Why `Dropout2d` instead of plain `Dropout` on conv maps:** Nearby pixels in a feature map are strongly correlated; plain `Dropout` drops isolated pixels that neighbors immediately fill in. `Dropout2d` zeros **entire feature channels**, forcing the network not to rely on one texture filter.
- **Strengths / Weaknesses:** Fast, strong baseline (`98.04%`), `0.9977` `beach` F1. Weakest on `medium_residential` (`0.9271` F1, `89.90%` recall) because uniform `3×3` convs have a narrower multi-scale view.

---

## 2. `model2_multiscale` — `MultiScaleInceptionAerialNet` (Bucket A)
**Location:** `src/models.py` | **Params:** `2,710,603` | **Val Acc:** **`97.78%`** (1-view), `97.69%` (8-TTA)

- **Core idea (2 sentences):** Every `MultiScaleBlock` splits features into 4 parallel branches (`1×1`, `3×3`, dilated `3×3` with `dilation=2`, and `AvgPool3×3 + 1×1`) so it can simultaneously see small objects (cars, rooftops) and wide context (yards, roads, shorelines). Each block fuses the branches, applies `SEBlock` channel attention, and adds a `1×1`/identity residual skip connection.
- **Tensor shape flow:**
  `(B, 3, 256, 256)` → `Stem (5×5 s2 + MaxPool)` `(B, 64, 64, 64)` → `ms1` `(B, 128, 64, 64)` → `down1 (3×3 s2)` `(B, 192, 32, 32)` → `ms2` `(B, 256, 32, 32)` → `down2 (3×3 s2)` `(B, 384, 16, 16)` → `ms3` `(B, 512, 16, 16)` → `Concat(GAP, GMP)` `(B, 1024)` → `LayerNorm → Drop(0.35) → Linear(256) → GELU → Drop(0.2) → Linear(11)` → `(B, 11)`.
- **What `SEBlock` does:** Squeezes `(B, C, H, W)` to `(B, C)` via `AdaptiveAvgPool2d(1)`, passes it through a tiny 2-layer MLP (`C → C//8 → C`) + `Sigmoid`, and multiplies channel-wise (`x * w`). That lets the network turn up "sand" vs. "dock" channels dynamically per image.
- **Strengths / Weaknesses:** Lowest single-model overall acc (`97.78%`), **but** hits `1.0000` F1 on `parking_lot` and jumps `medium_residential` F1 from `0.9271` → **`0.9457`** — making it a high-value ensemble partner (`0.1985` weight).

---

## 3. `model3_densenet` — `CustomDenseAerialNet` (Bucket A — Best Single Custom Model)
**Location:** `src/models.py` | **Params:** `2,897,835` | **Val Acc:** **`98.34%`** (1-view), `98.08%` (8-TTA)

- **Core idea (2 sentences):** Instead of overwriting earlier features, each `DenseLayer` concatenates its new `growth_rate=32` channels onto all previous channels in the block, giving the final classifier direct access to both low-level edges and high-level semantics. Pre-activation `BN → ReLU → 1×1 (4×gr=128) → BN → ReLU → 3×3 (32)` bottlenecks keep parameters compact (`2.90M`) while `TransitionLayer` halves channels and spatial size between blocks.
- **Tensor shape flow:**
  `(B, 3, 256, 256)` → `Stem (3×3 s2 + MaxPool)` `(B, 64, 64, 64)` → `db1 (6 layers)` `(B, 256, 64, 64)` → `tr1` `(B, 128, 32, 32)` → `db2 (8 layers)` `(B, 384, 32, 32)` → `tr2` `(B, 192, 16, 16)` → `db3 (12 layers)` `(B, 576, 16, 16)` → `tr3` `(B, 288, 8, 8)` → `db4 (8 layers)` `(B, 544, 8, 8)` → `BN-ReLU-GAP` `(B, 544)` → `Drop(0.35) → Linear(544→11)` → `(B, 11)`.
- **What breaks if `growth_rate` or bottleneck is too small:** Initially `CustomDenseAerialNet` was `438K` params (`gr=24`, `2×` bottleneck, `(4,5,6,4)`), which would underfit subtle residential spacing. Scaling to `gr=32`, `4×` bottleneck, `(6,8,12,8)` pushed it to **`98.34%`** — our best single from-scratch model and highest ensemble weight (`0.3362`).
- **Strengths / Weaknesses:** Best `river` F1 (`0.9887`) and `harbor` (`0.9954`) among custom models; `medium_residential` F1 `0.9455`.

---

## 4. `model4_convmixer` — `CustomConvMixerAttentionNet` (Bucket A)
**Location:** `src/models.py` | **Params:** `2,904,685` | **Val Acc:** `98.17%` (1-view), **`98.17%`** (8-TTA)

- **Core idea (2 sentences):** A 3-layer `3×3` stride-2 stem downsamples `256×256` to a `32×32` grid with `384` channels, followed by 10 **isotropic** `ConvMixerLayer` blocks that keep resolution constant (`32×32`) while mixing space with large `7×7` depthwise convolutions (`groups=384`) and mixing channels with `1×1` pointwise convolutions. At the end, `SpatialAttention` (`7×7` conv over channel avg+max maps) and `SEBlock` highlight *where* and *what* matters before pooling.
- **Tensor shape flow:**
  `(B, 3, 256, 256)` → `Stem (3×3 s2 × 3: 3→128→256→384)` `(B, 384, 32, 32)` → `10 × ConvMixerLayer` `(B, 384, 32, 32)` → `SpatialAttention(7×7)` `(B, 384, 32, 32)` → `SEBlock(r=8)` `(B, 384, 32, 32)` → `GAP → LayerNorm(384) → Drop(0.3) → Linear(384→11)` → `(B, 11)`.
- **Why we changed the stem from `64×64` to `32×32`:** Running 10 `7×7` depthwise blocks at `64×64` used `7.42 GB` VRAM at `bs=32` (OOM on our 6.44 GB RTX 3050) and took `424s/epoch`. A 3-layer `3×3` stride-2 stem (`32×32`) cut peak VRAM to `2.36 GB`, sped up training `3.5×` (`120s/epoch`), and achieved `98.17%` val accuracy.
- **Strengths / Weaknesses:** `1.0000` F1 on `parking_lot`, `0.9976` on `storage_tanks`, `0.9605` on `dense_residential`; second-highest custom weight (`0.2176`).

---

## 5. `resnet50` — Pretrained ResNet-50 (Bucket B — Supplementary Only)
**Location:** `models/transfer_learning/resnet50/train_resnet50.py` | **Params:** `23,530,571` | **Val Acc:** `98.69%` (1-view), **`98.69%`** (8-TTA)

- **Core idea (2 sentences):** Off-the-shelf ImageNet-pretrained `torchvision.models.resnet50` with a new `Linear(2048, 11)` head, trained in 2 stages: 8 epochs on `fc` only, then 15 epochs fine-tuning `layer3 + layer4 + fc` with differential learning rates (`5e-5`, `1e-4`, `5e-4`).
- **Critical bug we fixed:** Calling `model.train()` when backbone layers are frozen still updates their `BatchNorm2d` running mean/variance to match new batches while their weights stay frozen — corrupting ImageNet feature stats. In `train_resnet50.py`, we explicitly set `model.eval()` and only call `.train()` on the unfrozen submodules (`model.fc.train()` in Stage 1; `model.layer3.train()`, `model.layer4.train()`, `model.fc.train()` in Stage 2).
- **Eligibility:** **Does not count toward the 4 from-scratch models.** Used strictly as a supplementary Bucket B member in the final 5-model ensemble (`0.2393` weight).
