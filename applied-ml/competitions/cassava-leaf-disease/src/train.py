import os
import torch
import torch.nn as nn
import pandas as pd
from collections import Counter
from src.data import get_dataloaders
from src.model import get_model

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        #clear gradients
        optimizer.zero_grad()
        #forward
        outputs = model(images)
        #loss
        loss = criterion(outputs, labels)
        #backward
        loss.backward()
        #step
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)

def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            #forward
            outputs = model(images)
            #loss
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            #count correct
            predicted = torch.argmax(outputs, dim=1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        accuracy = correct / total
    return total_loss / len(loader), accuracy


if __name__ == "__main__":
    #1. device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    #2. data
    dataloaders = get_dataloaders(csv_path="data/raw/train.csv", img_dir="data/raw/train_images", batch_size=32)
    train_loader, val_loader, test_loader = dataloaders
    #3. model
    model = get_model(num_classes=5, pretrained=True)
    model = model.to(device)

    df = pd.read_csv("data/raw/train.csv")
    counts = Counter(df["label"])
    total = sum(counts.values())

    class_weights = torch.tensor(
        [total / (len(counts) * counts[i]) for i in range(len(counts))],
        dtype=torch.float,
    ).to(device)

    #4. loss
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    #5. optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    #6. training loop
    num_epochs = 10
    best_accuracy = 0.0
    checkpoint_dir = "models/checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)

    for epoch in range(num_epochs):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_accuracy = validate(model, val_loader, criterion, device)
        print(f"Epoch [{epoch+1}/{num_epochs}], Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val Accuracy: {val_accuracy:.4f}")

        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            checkpoint_path = os.path.join(checkpoint_dir, "best_model.pth")
            torch.save(model.state_dict(), checkpoint_path)
            print("Best model saved with accuracy: {:.4f}".format(best_accuracy))