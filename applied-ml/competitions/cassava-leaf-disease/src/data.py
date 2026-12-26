import pandas as pd
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from src.dataset import CassavaDataset, train_transform, val_transform

def get_dataloaders(csv_path, img_dir, batch_size=32):
    # 1. Read csv
    df = pd.read_csv(csv_path)
    # 2. Split train / temp (stratify)
    train_df, temp_df = train_test_split(df, test_size=0.3, stratify=df['label'], random_state=42)
    # 3. Split temp / val / test (stratify)
    val_df, test_df = train_test_split(temp_df, test_size=0.5, stratify=temp_df['label'], random_state=42)
    # 4. Create 3 Datasets
    train_dataset = CassavaDataset(train_df, img_dir, transform=train_transform)
    val_dataset = CassavaDataset(val_df, img_dir, transform=val_transform)
    test_dataset = CassavaDataset(test_df, img_dir, transform=val_transform)
    # 5. Create 3 DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    # 6. Return them
    return train_loader, val_loader, test_loader