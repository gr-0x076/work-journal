# Competition ML-002: Kaggle Cassava Leaf Disease Classification (V1 → V2)

- **Standalone Repo:** [`gr-0x076/cassava-leaf-disease`](https://github.com/gr-0x076/cassava-leaf-disease)
- **Source Code (Mirror):** [`applied-ml/competitions/cassava-leaf-disease/src/`](./competitions/cassava-leaf-disease/src/)
- **Platform:** [Kaggle Cassava Leaf Disease Classification](https://www.kaggle.com/competitions/cassava-leaf-disease-classification) *(Code Competition, 21,397 training images, 5 classes)*
- **Evaluation Metric:** Multi-Class Classification Accuracy *(61.5% majority class CMD)*
- **Best Verified Held-Out Test Accuracy (V2, identical 15% split `n=3,210`):** **`89.50%`** (`0.8034` Macro-F1 with 4× Flip TTA; **`88.94%`** single-view)
- **Kaggle Official Scores (V2 single-view, CPU):** **Private LB: `0.8875`** · **Public LB: `0.8855`** *(up **`+0.3275`** from V1 `0.56` LB)*
- **Status:** **Submitted & Verified on Kaggle ✅** *(4× TTA GPU rerun optional follow-up)*

---

## 1. End-to-End Progression (Apples-to-Apples 70 / 15 / 15 Stratified Split, `seed=42`)

| Iteration | Architecture & Recipe | Resolution | Loss Function | Val Acc | Test Acc (`n=3,210`) | Test Macro-F1 | Kaggle LB |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **V1 (stale root ckpt)** | `ResNet18`, `Adam(1e-3)`, HFlip only *(SHA `af4e1415...`)* | `224×224` | Weighted CE | — | `58.13%` | — | `0.56` |
| **V1 (best local ckpt)** | `ResNet18`, `Adam(1e-3)`, HFlip only *(SHA `0d5bc296...`)* | `224×224` | Weighted CE | — | `73.33%` | `0.6176` | — |
| **V2 Stage 1 (single)** | `ConvNeXt-Tiny`, `AdamW(2e-4)`, warmup + cosine, `bf16` | `256×256` | `CE(label_smooth=0.1)` | `88.69%` | `88.88%` | — | — |
| **V2 Stage 1 (+4× TTA)** | Same + 4-view flip TTA | `256×256` | `CE(label_smooth=0.1)` | `88.82%` | `89.07%` | `0.7979` | — |
| **V2 Stage 2 (single)** | Progressive resize from Stage 1, `AdamW(4e-5)`, `bf16` *(submitted on CPU)* | `384×384` | `CE(label_smooth=0.1)` | **`89.50%`** | `88.94%` | — | **`0.8855` Pub / `0.8875` Priv** ✅ |
| **V2 Stage 2 (+4× TTA)** | **Winning checkpoint** *(SHA `2798a45a...`, 106.2 MB)* | **`384×384`** | **`CE(label_smooth=0.1)`** | **`89.47%`** | **`89.50%`** | **`0.8034`** | *Local GPU only* |

*(Total net gain: **`+16.17` percentage points local accuracy / `+0.1858` Macro-F1** over V1's best local checkpoint, **`+31.37` percentage points** local over the stale V1 checkpoint, and **`+0.3275` on Kaggle's hidden Private LB**: `0.56` → **`0.8875`**.)*

![V1 vs V2 Training Curve](./competitions/cassava-leaf-disease/reports/figures/v2_training_curve.png)

---

## 2. What Changed & Why (Engineering Decisions)

1. **Fixed Stale Checkpoint Bug:** Two different `best_model.pth` files existed locally. Auditing SHA-256 hashes and evaluating both on the held-out test set proved the root file scored `58.13%` (matching the `0.56` LB), while `models/checkpoints/best_model.pth` scored `73.33%`.
2. **Aligned Loss to Metric & Noisy Labels:** Removed inverse-frequency `class_weights` (which skewed decision boundaries away from true priors and crushed Accuracy) and switched to `CrossEntropyLoss(label_smoothing=0.1)` to handle Cassava's crowdsourced label noise.
3. **Upgraded Backbone (`ResNet18` → `ConvNeXt-Tiny`):** Modern depthwise-conv architecture pretrained on ImageNet-1K (`torchvision`, zero extra offline dependencies on Kaggle).
4. **Progressive Resizing (`256×256` 6 ep → `384×384` 3 ep) in `bf16` AMP:** Fast coarse feature adaptation at `256px` (~156 s/ep on RTX 3050 6GB), followed by fine-grained lesion refinement at `384px` (~337 s/ep).
5. **Domain-Specific Augmentations:** `RandomResizedCrop`, horizontal **and** vertical flips (leaves have no canonical orientation), `ColorJitter` (field sunlight/shadow shifts), and `RandomErasing` (occlusion robustness).
6. **Optimization Discipline:** `AdamW` with weight decay excluded on biases/normalization layers, 1-epoch linear warmup + Cosine Annealing, and gradient clipping (`1.0`).
7. **4× Flip Test-Time Augmentation (TTA):** Averages softmax probabilities across original, H-flip, V-flip, and HV-flip views (`+0.56%` on Stage 2 test set!).

---

## 3. Per-Class Precision & Recall (V1 Best vs V2 Stage 2 + 4× TTA)

| Class | Support | V1 Precision / Recall | V2 Precision / Recall | Key Shift |
| :--- | :---: | :---: | :---: | :--- |
| **0: CBB** | 163 | `37.8%` / `74.2%` | **`65.4%` / `63.8%`** | `+27.6%` precision (stopped 2× over-prediction) |
| **1: CBSD** | 329 | `68.4%` / `53.2%` | **`83.1%` / `80.9%`** | **`+27.7%` recall** |
| **2: CGM** | 358 | `46.3%` / `69.0%` | **`83.6%` / `82.4%`** | **`+37.3%` precision** |
| **3: CMD** | 1,974 | `96.0%` / `79.6%` | **`95.9%` / `97.3%`** | **`+17.7%` recall** |
| **4: Healthy** | 386 | `51.7%` / `62.2%` | **`76.6%` / `74.6%`** | **`+24.9%` precision** |

![V2 Test Confusion Matrix](./competitions/cassava-leaf-disease/reports/figures/v2_confusion_matrix.png)

*(Training metrics JSONs saved in [`reports/metrics/`](./competitions/cassava-leaf-disease/reports/metrics/). Model `.pth` binaries and raw images are excluded from git.)*

---

## 4. Files
* **V1 (Original baseline):** `src/data.py`, `src/dataset.py`, `src/model.py`, `src/train.py`, `src/evaluate.py`, `src/predict.py`, `reports/figures/confusion_matrix.png`
* **V2 (Upgraded GPU pipeline):** [`src/train_v2.py`](./competitions/cassava-leaf-disease/src/train_v2.py), [`src/evaluate_v2.py`](./competitions/cassava-leaf-disease/src/evaluate_v2.py), [`src/kaggle_inference_v2.py`](./competitions/cassava-leaf-disease/src/kaggle_inference_v2.py)

## 5. Next Upside (If Revisiting for Silver/Gold Territory)
* Train a diverse 2nd backbone (**`efficientnet_v2_s`** @ `384px`, already cached locally or on RTX 4080 16GB) + **5-fold CV** + **MixUp/CutMix** to push into **`90.5%+`**.
