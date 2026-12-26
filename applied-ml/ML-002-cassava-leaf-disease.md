# Competition ML-002: Kaggle Cassava Leaf Disease Classification (V1 Baseline)

- **Source Code:** [`applied-ml/competitions/cassava-leaf-disease/`](./competitions/cassava-leaf-disease/)
- **Platform:** [Kaggle Cassava Leaf Disease Classification](https://www.kaggle.com/competitions/cassava-leaf-disease-classification) *(Code Competition)*
- **Validation Metric:** Multi-Class Classification Accuracy (5 classes)
- **Local Held-Out Test Accuracy:** **`73.33%`** (`2354 / 3210` samples, from `models/checkpoints/best_model.pth`)
- **Kaggle Public/Private LB (V1):** **`0.56`** *(see Section 3 — two root causes identified, including a stale checkpoint upload)*
- **Status:** **V1 End-to-End Pipeline Shipped ✅** *(V2 `ConvNeXt` + RTX 4080 upgrade queued)*

---

## 1. Objective & Architecture

Classify smartphone images of cassava leaves into 5 categories:
- `0`: Cassava Bacterial Blight (CBB)
- `1`: Cassava Brown Streak Disease (CBSD)
- `2`: Cassava Green Mottle (CGM)
- `3`: Cassava Mosaic Disease (CMD) *(dominant majority class, ~61.5%)*
- `4`: Healthy

This was built end-to-end from scratch in pure PyTorch as a modular vision project:
- [`src/data.py`](./competitions/cassava-leaf-disease/src/data.py) — Stratified 70 / 15 / 15 train/val/test split + `DataLoader` factory (`batch_size=32`, `random_state=42`).
- [`src/dataset.py`](./competitions/cassava-leaf-disease/src/dataset.py) — Custom `CassavaDataset` + `Resize(224, 224)`, `RandomHorizontalFlip`, ImageNet normalization.
- [`src/model.py`](./competitions/cassava-leaf-disease/src/model.py) — Pretrained `resnet18` backbone with classification head replaced by `nn.Linear(in_features, 5)`.
- [`src/train.py`](./competitions/cassava-leaf-disease/src/train.py) — 10-epoch training loop (`Adam`, `lr=1e-3`, inverse-frequency class-weighted `CrossEntropyLoss`), saving best validation-accuracy checkpoint to `models/checkpoints/best_model.pth`.
- [`src/evaluate.py`](./competitions/cassava-leaf-disease/src/evaluate.py) — Held-out test evaluation, per-class recall, and confusion matrix generation (`reports/figures/confusion_matrix.png`).
- [`src/predict.py`](./competitions/cassava-leaf-disease/src/predict.py) — Standalone inference script generating `submission.csv` (submitted via an offline Kaggle GPU notebook because Cassava is a Code Competition).
- [`notebooks/01_eda.ipynb`](./competitions/cassava-leaf-disease/notebooks/01_eda.ipynb) — Initial exploratory image & label inspection.

---

## 2. Local Held-Out Test Results (`models/checkpoints/best_model.pth`)

Computed on the 15% stratified test split (`3,210` images) from [`confusion_matrix.png`](./competitions/cassava-leaf-disease/reports/figures/confusion_matrix.png):

| Class | True Count | Correct | Recall | Predicted Count | Key Error Pattern |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **0: CBB** | 163 | 121 | 74.2% | 320 | Over-predicted ~2× (precision 37.8%) |
| **1: CBSD** | 329 | 175 | 53.2% | 256 | Confused with CBB (54) & Healthy (54) |
| **2: CGM** | 358 | 247 | 69.0% | 534 | 219 CMD leaves misclassified as CGM |
| **3: CMD** | 1,974 | 1,571 | 79.6% | 1,636 | Under-predicted relative to prior (precision 96.0%) |
| **4: Healthy** | 386 | 240 | 62.2% | 464 | Confused with CBB (76) |
| **Overall** | **3,210** | **2,354** | **73.33%** | **3,210** | Weighted CE loss skewed decision boundaries |

![Test Confusion Matrix](./competitions/cassava-leaf-disease/reports/figures/confusion_matrix.png)

*(Model weight binaries `.pth`, raw dataset images, and the 1-row dummy local `submission.csv` are excluded from version control.)*

---

## 3. Root-Cause Diagnosis (Why V1 Scored `0.56` LB vs `73.33%` Local)

1. **Stale Checkpoint Uploaded to Kaggle:** Two distinct `best_model.pth` files existed locally (`best_model.pth` at root, SHA-256 `af4e1415...`, vs `models/checkpoints/best_model.pth`, SHA-256 `0d5bc296...`). Kaggle inference ran on the older root checkpoint rather than the newer checkpoint evaluated at `73.33%`.
2. **Loss / Metric Mismatch:** `src/train.py` used inverse-frequency `class_weights` in `nn.CrossEntropyLoss(weight=class_weights)`, heavily up-weighting rare classes while the competition scores **unweighted Accuracy**. The confusion matrix confirms the exact symptom: `CBB` precision collapsed to `37.8%` while majority class `CMD` (`96.0%` precision) was under-predicted.
3. **Training Recipe Limits (CPU V1):** `resnet18` @ `224x224` with only `RandomHorizontalFlip`, `Adam(lr=1e-3)` applied uniformly to pretrained backbone layers, trained for 10 epochs on CPU (`torch==2.15.0+cpu`).

---

## 4. Planned V2 Upgrades (Phase 3 — RTX 4080 `bf16`)
- Upload the correct checkpoint (`models/checkpoints/best_model.pth`) as baseline sanity check.
- Replace weighted CE with standard `CrossEntropyLoss(label_smoothing=0.1)` (aligned with Accuracy + noisy crowdsourced labels).
- Upgrade backbone to `convnext_base` / `eva02` at `384x384`+ with Albumentations (`RandomResizedCrop`, `Flip`, `ColorJitter`, `CoarseDropout`, Mixup/CutMix).
- Use `AdamW`, discriminative LR / Cosine Annealing, `bf16` AMP, and 5-fold CV + Test-Time Augmentation (TTA).
