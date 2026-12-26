import json

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

from src.data import get_dataloaders
from src.model import get_model
from src.train import validate


def evaluate_test_set():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, _, test_loader = get_dataloaders(
        csv_path="data/raw/train.csv",
        img_dir="data/raw/train_images",
        batch_size=32,
    )

    model = get_model(num_classes=5, pretrained=False)
    model.load_state_dict(
        torch.load(
            "models/checkpoints/best_model.pth",
            map_location=device,
            weights_only=True,
        )
    )
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    test_loss, test_accuracy = validate(model, test_loader, criterion, device)
    print(f"Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.4f}")

    all_labels = []
    all_predictions = []

    model.eval()
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            predictions = torch.argmax(outputs, dim=1).cpu()

            all_labels.extend(labels.tolist())
            all_predictions.extend(predictions.tolist())

    cm = confusion_matrix(all_labels, all_predictions, labels=list(range(5)))

    with open("data/raw/label_num_to_disease_map.json", "r") as file:
        class_names = list(json.load(file).values())

    print("\nPer-class accuracy (recall):")
    per_class_accuracy = cm.diagonal() / cm.sum(axis=1).clip(min=1)
    for class_name, accuracy in zip(class_names, per_class_accuracy):
        print(f"{class_name}: {accuracy:.4f}")

    plt.figure(figsize=(10, 8))
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title("Test Confusion Matrix")
    plt.colorbar()
    tick_marks = range(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45, ha="right")
    plt.yticks(tick_marks, class_names)

    for row in range(cm.shape[0]):
        for column in range(cm.shape[1]):
            plt.text(column, row, str(cm[row, column]), ha="center", va="center")

    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig("reports/figures/confusion_matrix.png", dpi=150)
    print("\nSaved confusion matrix to reports/figures/confusion_matrix.png")


if __name__ == "__main__":
    evaluate_test_set()