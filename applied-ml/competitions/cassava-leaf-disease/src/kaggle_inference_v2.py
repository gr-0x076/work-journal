"""
Self-contained offline Kaggle Code Competition inference script for Cassava V2.
Paste this entire file into a single Kaggle notebook cell with:
  - Accelerator: GPU T4 / P100
  - Internet: OFF
  - Inputs: cassava-leaf-disease-classification + your uploaded model dataset (.pth)

Supports either a single checkpoint or an ensemble of checkpoints matching CHECKPOINT_SPECS.
"""
import glob
import os

import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm

# ============================================================
# 1. CONFIG — MATCH EXACTLY WHAT YOU UPLOADED TO KAGGLE
# ============================================================
CHECKPOINT_SPECS = [
    # (filename_substring, arch, img_size, drop_rate, weight)
    ("convnext_tiny_s384_split70_stage2_best.pth", "convnext_tiny", 384, 0.2, 1.0),
    # Add efficientnet_v2_s if you also upload a second model:
    # ("efficientnet_v2_s_s384_split70_stage2_best.pth", "efficientnet_v2_s", 384, 0.2, 1.0),
]
USE_TTA_4X = True
BATCH_SIZE = 32
NUM_WORKERS = 2

# ============================================================
# 2. DEVICE & MODEL BUILDER
# ============================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
if device.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")


def build_model(arch: str, num_classes: int = 5, drop_rate: float = 0.2) -> nn.Module:
    if arch == "convnext_tiny":
        model = models.convnext_tiny(weights=None)
        in_features = model.classifier[2].in_features
        model.classifier[2] = nn.Sequential(nn.Dropout(p=drop_rate), nn.Linear(in_features, num_classes))
    elif arch == "convnext_small":
        model = models.convnext_small(weights=None)
        in_features = model.classifier[2].in_features
        model.classifier[2] = nn.Sequential(nn.Dropout(p=drop_rate), nn.Linear(in_features, num_classes))
    elif arch == "efficientnet_v2_s":
        model = models.efficientnet_v2_s(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier[0] = nn.Dropout(p=drop_rate, inplace=True)
        model.classifier[1] = nn.Linear(in_features, num_classes)
    elif arch == "resnet50":
        model = models.resnet50(weights=None)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(nn.Dropout(p=drop_rate), nn.Linear(in_features, num_classes))
    else:
        raise ValueError(f"Unsupported architecture: {arch}")
    return model


def build_val_transform(img_size: int):
    return transforms.Compose([
        transforms.Resize(int(round(img_size * 1.08))),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


# ============================================================
# 3. TEST DATASET
# ============================================================
class CassavaTestDataset(Dataset):
    def __init__(self, img_dir: str, transform):
        self.img_dir = img_dir
        self.img_names = sorted([
            n for n in os.listdir(img_dir) if n.lower().endswith((".jpg", ".jpeg", ".png"))
        ])
        self.transform = transform

    def __len__(self):
        return len(self.img_names)

    def __getitem__(self, idx):
        name = self.img_names[idx]
        path = os.path.join(self.img_dir, name)
        with Image.open(path) as img:
            img = self.transform(img.convert("RGB"))
        return img, name


test_dirs = glob.glob("/kaggle/input/**/test_images", recursive=True)
if not test_dirs:
    raise FileNotFoundError("test_images not found in /kaggle/input!")
TEST_DIR = test_dirs[0]
print(f"Using TEST_DIR: {TEST_DIR}")

all_pths = glob.glob("/kaggle/input/**/*.pth", recursive=True)
print("Available .pth files in /kaggle/input:", all_pths)

# ============================================================
# 4. RUN INFERENCE (+ 4X FLIP TTA) & OPTIONAL ENSEMBLE
# ============================================================
img_names = None
weighted_probs = None
total_weight = 0.0

for fname_key, arch, img_size, drop_rate, weight in CHECKPOINT_SPECS:
    matches = [p for p in all_pths if fname_key in os.path.basename(p)]
    if not matches:
        raise FileNotFoundError(f"Checkpoint '{fname_key}' not found! Found: {all_pths}")
    ckpt_path = matches[0]
    print(f"\nLoading [{arch} @ {img_size}px | w={weight}] from {ckpt_path}")

    model = build_model(arch, num_classes=5, drop_rate=drop_rate).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()

    ds = CassavaTestDataset(TEST_DIR, transform=build_val_transform(img_size))
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    probs_chunks = []
    names_acc = []
    with torch.no_grad():
        for images, names in tqdm(loader, desc=f"{arch}@{img_size}"):
            images = images.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                if USE_TTA_4X:
                    views = [
                        images,
                        torch.flip(images, dims=[3]),
                        torch.flip(images, dims=[2]),
                        torch.flip(images, dims=[2, 3]),
                    ]
                    probs = sum(F.softmax(model(v).float(), dim=1) for v in views) / len(views)
                else:
                    probs = F.softmax(model(images).float(), dim=1)
            probs_chunks.append(probs.cpu())
            names_acc.extend(names)

    model_probs = torch.cat(probs_chunks, dim=0)
    if img_names is None:
        img_names = names_acc
        weighted_probs = model_probs * weight
    else:
        assert img_names == names_acc, "Image ordering mismatch!"
        weighted_probs += model_probs * weight
    total_weight += weight

final_probs = weighted_probs / total_weight
final_preds = torch.argmax(final_probs, dim=1).tolist()

# ============================================================
# 5. SAVE & VERIFY SUBMISSION
# ============================================================
sub_df = pd.DataFrame({"image_id": img_names, "label": final_preds})
assert list(sub_df.columns) == ["image_id", "label"]
assert sub_df["label"].isnull().sum() == 0
sub_df.to_csv("/kaggle/working/submission.csv", index=False)

print(f"\nDONE! Saved /kaggle/working/submission.csv ({len(sub_df)} rows)")
print("Predicted class distribution:")
print(sub_df["label"].value_counts().sort_index())
print(sub_df.head())
