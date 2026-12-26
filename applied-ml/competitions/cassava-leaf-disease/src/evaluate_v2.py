import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def save_confusion_matrix(cm: np.ndarray, class_names: list[str], title: str, out_path: Path):
    plt.figure(figsize=(9, 7.5))
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title(title, fontsize=11.5, pad=12)
    plt.colorbar()
    ticks = range(len(class_names))
    plt.xticks(ticks, class_names, rotation=30, ha="right")
    plt.yticks(ticks, class_names)

    thresh = cm.max() / 2.0
    for r in range(cm.shape[0]):
        for c in range(cm.shape[1]):
            color = "white" if cm[r, c] > thresh else "black"
            plt.text(c, r, str(cm[r, c]), ha="center", va="center", color=color, fontsize=10)

    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="models/v2")
    parser.add_argument("--runs", nargs="+", required=True, help="Run names inside out-dir")
    parser.add_argument("--weights", nargs="*", type=float, default=None)
    parser.add_argument("--label-map", type=str, default="data/raw/label_num_to_disease_map.json")
    parser.add_argument("--fig-path", type=str, default="reports/figures/v2_confusion_matrix.png")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    with open(args.label_map) as f:
        label_map = json.load(f)
    class_names = [label_map[str(i)] for i in range(5)]

    probs_list = []
    labels = None
    for r in args.runs:
        p = np.load(out_dir / f"{r}_test_probs_tta.npy")
        y = np.load(out_dir / f"{r}_test_labels.npy")
        if labels is None:
            labels = y
        else:
            assert np.array_equal(labels, y), f"Label mismatch for {r}"
        acc = accuracy_score(y, p.argmax(axis=1))
        mf1 = f1_score(y, p.argmax(axis=1), average="macro")
        print(f"Single  {r:42s} | test_acc_tta4: {acc:.4f} | macro_f1: {mf1:.4f}")
        probs_list.append(p)

    if args.weights and len(args.weights) == len(probs_list):
        w = np.array(args.weights, dtype=np.float64)
        w = w / w.sum()
    else:
        w = np.ones(len(probs_list), dtype=np.float64) / len(probs_list)

    ens_probs = sum(wi * pi for wi, pi in zip(w, probs_list))
    ens_preds = ens_probs.argmax(axis=1)
    ens_acc = accuracy_score(labels, ens_preds)
    ens_f1 = f1_score(labels, ens_preds, average="macro")
    cm = confusion_matrix(labels, ens_preds, labels=list(range(5)))

    print(f"\nENSEMBLE ({' + '.join(args.runs)}) | test_acc: {ens_acc:.4f} | macro_f1: {ens_f1:.4f}")
    print("\nPer-class recall & precision:")
    for i, name in enumerate(class_names):
        tp = cm[i, i]
        rec = tp / max(1, cm[i].sum())
        prec = tp / max(1, cm[:, i].sum())
        print(f"  {i} ({name:34s}): recall={rec:.4f}, precision={prec:.4f}, support={cm[i].sum()}")

    save_confusion_matrix(
        cm,
        class_names,
        f"V2 Test Confusion Matrix (Acc: {ens_acc:.4f}, Macro-F1: {ens_f1:.4f})",
        Path(args.fig_path),
    )
    print(f"\nSaved figure: {args.fig_path}")


if __name__ == "__main__":
    main()
