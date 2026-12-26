import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class CassavaDatasetV2(Dataset):
    def __init__(self, df: pd.DataFrame, img_dir: str, transform=None):
        self.img_names = df["image_id"].values
        self.labels = df["label"].values.astype(np.int64) if "label" in df.columns else None
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self) -> int:
        return len(self.img_names)

    def __getitem__(self, idx: int):
        path = os.path.join(self.img_dir, self.img_names[idx])
        with Image.open(path) as img:
            img = img.convert("RGB")
            if self.transform is not None:
                img = self.transform(img)
        if self.labels is None:
            return img, self.img_names[idx]
        return img, self.labels[idx]


def build_transforms(img_size: int):
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.6, 1.0), ratio=(0.8, 1.25)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomApply([
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.05)
        ], p=0.7),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.12), ratio=(0.3, 3.3), value=0),
    ])

    val_tf = transforms.Compose([
        transforms.Resize(int(round(img_size * 1.08))),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    return train_tf, val_tf


def build_model(arch: str, num_classes: int = 5, pretrained: bool = True, drop_rate: float = 0.2) -> nn.Module:
    if arch == "convnext_tiny":
        weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        model = models.convnext_tiny(weights=weights)
        in_features = model.classifier[2].in_features
        model.classifier[2] = nn.Sequential(
            nn.Dropout(p=drop_rate),
            nn.Linear(in_features, num_classes),
        )
    elif arch == "convnext_small":
        weights = models.ConvNeXt_Small_Weights.DEFAULT if pretrained else None
        model = models.convnext_small(weights=weights)
        in_features = model.classifier[2].in_features
        model.classifier[2] = nn.Sequential(
            nn.Dropout(p=drop_rate),
            nn.Linear(in_features, num_classes),
        )
    elif arch == "efficientnet_v2_s":
        weights = models.EfficientNet_V2_S_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_v2_s(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier[0] = nn.Dropout(p=drop_rate, inplace=True)
        model.classifier[1] = nn.Linear(in_features, num_classes)
    elif arch == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=drop_rate),
            nn.Linear(in_features, num_classes),
        )
    elif arch == "swin_v2_t":
        weights = models.Swin_V2_T_Weights.DEFAULT if pretrained else None
        model = models.swin_v2_t(weights=weights)
        in_features = model.head.in_features
        model.head = nn.Sequential(
            nn.Dropout(p=drop_rate),
            nn.Linear(in_features, num_classes),
        )
    else:
        raise ValueError(f"Unsupported architecture: {arch}")
    return model


def build_optimizer(model: nn.Module, lr: float, weight_decay: float):
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower():
            no_decay.append(param)
        else:
            decay.append(param)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
    )


def get_lr_lambda(warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.01):
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine
    return lr_lambda


def get_split_dfs(csv_path: str, fold: int, n_splits: int = 5, seed: int = 42):
    df = pd.read_csv(csv_path)
    if fold < 0:
        # Exact same 70 / 15 / 15 stratified split as V1 for apples-to-apples benchmark
        train_df, temp_df = train_test_split(df, test_size=0.3, stratify=df["label"], random_state=seed)
        val_df, test_df = train_test_split(temp_df, test_size=0.5, stratify=temp_df["label"], random_state=seed)
        return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = list(skf.split(df, df["label"]))
    tr_idx, va_idx = splits[fold]
    return df.iloc[tr_idx].reset_index(drop=True), df.iloc[va_idx].reset_index(drop=True), None


@torch.no_grad()
def predict_probs(model: nn.Module, loader: DataLoader, device: torch.device, tta: bool = False):
    model.eval()
    all_probs = []
    all_labels = []
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            if tta:
                views = [
                    images,
                    torch.flip(images, dims=[3]),
                    torch.flip(images, dims=[2]),
                    torch.flip(images, dims=[2, 3]),
                ]
                probs = sum(F.softmax(model(v).float(), dim=1) for v in views) / len(views)
            else:
                probs = F.softmax(model(images).float(), dim=1)
        all_probs.append(probs.cpu().numpy())
        all_labels.append(labels.numpy())

    return np.concatenate(all_probs, axis=0), np.concatenate(all_labels, axis=0)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
    grad_accum: int = 1,
    grad_clip: float = 1.0,
) -> float:
    model.train()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    total_loss = 0.0
    optimizer.zero_grad(set_to_none=True)

    n_batches = len(loader)
    for step, (images, labels) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            outputs = model(images)
            loss = criterion(outputs, labels) / grad_accum

        loss.backward()
        total_loss += loss.item() * grad_accum

        if (step + 1) % grad_accum == 0 or (step + 1) == n_batches:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()

    return total_loss / n_batches


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", type=str, default="convnext_tiny")
    parser.add_argument("--img-size", type=int, default=384)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.02)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--drop-rate", type=float, default=0.2)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--fold", type=int, default=-1, help="-1 for V1 70/15/15 split; 0..4 for 5-fold CV")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", type=str, default="v2")
    parser.add_argument("--init-weights", type=str, default="", help="Optional checkpoint to resume/fine-tune from (progressive resizing)")
    parser.add_argument("--min-lr-ratio", type=float, default=0.02)
    parser.add_argument("--out-dir", type=str, default="models/v2")
    parser.add_argument("--csv-path", type=str, default="data/raw/train.csv")
    parser.add_argument("--img-dir", type=str, default="data/raw/train_images")
    parser.add_argument("--max-steps-check", action="store_true", help="Run 1 fast timing epoch check")
    args = parser.parse_args()

    seed_everything(args.seed + max(0, args.fold))
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_name = f"{args.arch}_s{args.img_size}_{'split70' if args.fold < 0 else f'fold{args.fold}'}_{args.tag}"

    train_df, val_df, test_df = get_split_dfs(args.csv_path, args.fold, seed=args.seed)
    train_tf, val_tf = build_transforms(args.img_size)

    train_ds = CassavaDatasetV2(train_df, args.img_dir, transform=train_tf)
    val_ds = CassavaDatasetV2(val_df, args.img_dir, transform=val_tf)

    loader_kwargs = dict(
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False, **loader_kwargs)
    test_loader = None
    if test_df is not None:
        test_ds = CassavaDatasetV2(test_df, args.img_dir, transform=val_tf)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size * 2, shuffle=False, **loader_kwargs)

    print(
        f"Run: {run_name} | device: {device} | train: {len(train_ds)} | val: {len(val_ds)} | "
        f"test: {len(test_df) if test_df is not None else 0} | eff_bs: {args.batch_size * args.grad_accum}",
        flush=True,
    )

    model = build_model(
        args.arch, num_classes=5, pretrained=(not args.init_weights), drop_rate=args.drop_rate
    ).to(device)
    if args.init_weights:
        print(f"Loading initial weights from {args.init_weights}", flush=True)
        model.load_state_dict(torch.load(args.init_weights, map_location=device, weights_only=True))
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = build_optimizer(model, lr=args.lr, weight_decay=args.weight_decay)

    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, steps_per_epoch if not args.init_weights else steps_per_epoch // 3)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, get_lr_lambda(warmup_steps, total_steps, min_lr_ratio=args.min_lr_ratio)
    )

    if args.max_steps_check:
        t0 = time.time()
        model.train()
        it = iter(train_loader)
        use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
        amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
        for i in range(10):
            imgs, lbls = next(it)
            imgs, lbls = imgs.to(device, non_blocking=True), lbls.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                loss = criterion(model(imgs), lbls) / args.grad_accum
            loss.backward()
            if (i + 1) % args.grad_accum == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        elapsed = time.time() - t0
        est_epoch = elapsed * (len(train_loader) / 10.0)
        peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        print(f"CHECK OK | 10 batches: {elapsed:.2f}s | est epoch: {est_epoch:.1f}s | peak VRAM: {peak_mb:.0f} MB", flush=True)
        return

    best_val_acc = 0.0
    best_epoch = 0
    history = []
    ckpt_path = out_dir / f"{run_name}_best.pth"

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler, device, grad_accum=args.grad_accum
        )
        val_probs, val_labels = predict_probs(model, val_loader, device, tta=False)
        val_preds = val_probs.argmax(axis=1)
        val_acc = accuracy_score(val_labels, val_preds)
        val_f1 = f1_score(val_labels, val_preds, average="macro")
        cur_lr = optimizer.param_groups[0]["lr"]
        dt = time.time() - t0

        history.append({
            "epoch": epoch,
            "train_loss": round(float(train_loss), 5),
            "val_acc": round(float(val_acc), 5),
            "val_macro_f1": round(float(val_f1), 5),
            "lr": float(cur_lr),
            "seconds": round(float(dt), 1),
        })

        marker = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            torch.save(model.state_dict(), ckpt_path)
            marker = "  <-- BEST"

        print(
            f"Epoch [{epoch:02d}/{args.epochs:02d}] | loss: {train_loss:.4f} | "
            f"val_acc: {val_acc:.4f} | val_f1: {val_f1:.4f} | lr: {cur_lr:.2e} | {dt:.1f}s{marker}",
            flush=True,
        )

    # Load best checkpoint and evaluate both single-view and 4x flip TTA
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    val_probs_tta, val_labels = predict_probs(model, val_loader, device, tta=True)
    val_acc_tta = accuracy_score(val_labels, val_probs_tta.argmax(axis=1))
    val_f1_tta = f1_score(val_labels, val_probs_tta.argmax(axis=1), average="macro")
    np.save(out_dir / f"{run_name}_val_probs_tta.npy", val_probs_tta)
    np.save(out_dir / f"{run_name}_val_labels.npy", val_labels)

    summary = {
        "run_name": run_name,
        "arch": args.arch,
        "img_size": args.img_size,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "label_smoothing": args.label_smoothing,
        "fold": args.fold,
        "best_epoch": best_epoch,
        "best_val_acc": round(float(best_val_acc), 5),
        "val_acc_tta4": round(float(val_acc_tta), 5),
        "val_macro_f1_tta4": round(float(val_f1_tta), 5),
        "checkpoint": str(ckpt_path),
        "history": history,
    }

    if test_loader is not None:
        test_probs_raw, test_labels = predict_probs(model, test_loader, device, tta=False)
        test_probs_tta, _ = predict_probs(model, test_loader, device, tta=True)
        test_acc_raw = accuracy_score(test_labels, test_probs_raw.argmax(axis=1))
        test_acc_tta = accuracy_score(test_labels, test_probs_tta.argmax(axis=1))
        test_f1_tta = f1_score(test_labels, test_probs_tta.argmax(axis=1), average="macro")
        np.save(out_dir / f"{run_name}_test_probs_tta.npy", test_probs_tta)
        np.save(out_dir / f"{run_name}_test_probs_raw.npy", test_probs_raw)
        np.save(out_dir / f"{run_name}_test_labels.npy", test_labels)
        summary["test_acc_raw"] = round(float(test_acc_raw), 5)
        summary["test_acc_tta4"] = round(float(test_acc_tta), 5)
        summary["test_macro_f1_tta4"] = round(float(test_f1_tta), 5)
        summary["confusion_matrix_tta4"] = confusion_matrix(
            test_labels, test_probs_tta.argmax(axis=1), labels=list(range(5))
        ).tolist()
        print(
            f"FINAL TEST | single-view acc: {test_acc_raw:.4f} | 4x TTA acc: {test_acc_tta:.4f} | "
            f"4x TTA macro-F1: {test_f1_tta:.4f}",
            flush=True,
        )
    else:
        print(f"FINAL VAL  | single-view acc: {best_val_acc:.4f} | 4x TTA acc: {val_acc_tta:.4f}", flush=True)

    with open(out_dir / f"{run_name}_metrics.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved metrics to {out_dir / f'{run_name}_metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
