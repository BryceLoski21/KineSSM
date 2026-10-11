import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
import torch
from data_processing import CLSDataLoader


def build_dataset(device, data_dir, batch_size=32, seed=42, num_classes=5):
    class STGCNDataset(Dataset):
        def __init__(self, ori_data, labels):
            self.ori_data = ori_data
            self.labels = labels

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, idx):
            data = self.ori_data[idx]
            data = data.permute(1, 2, 0)
            return data, self.labels[idx]

    loader = CLSDataLoader(data_dir)

    print("Loading all exercise data...")
    ori_data, labels = loader.load_all_data()

    print(f"\nTotal samples: {len(labels)} (class dist: {torch.bincount(labels).tolist()})")

    dataseed = seed

    ori_train, ori_temp, y_train, y_temp = train_test_split(
        ori_data, labels,
        test_size=0.2,
        random_state=dataseed,
        shuffle=True,
        stratify=labels
    )

    ori_val, ori_test, y_val, y_test = train_test_split(
        ori_temp, y_temp,
        test_size=0.5,
        random_state=dataseed,
        shuffle=True,
        stratify=y_temp
    )

    print(f"\nActual splits:")
    print(f"Train: {len(y_train)} (class dist: {torch.bincount(y_train).tolist()})")
    print(f"Val: {len(y_val)} (class dist: {torch.bincount(y_val).tolist()})")
    print(f"Test: {len(y_test)} (class dist: {torch.bincount(y_test).tolist()})")

    loader.fit_scalers(ori_train)

    ori_train_final, y_train_final = loader.transform_data(ori_train, y_train)
    ori_val_final, y_val_final = loader.transform_data(ori_val, y_val)
    ori_test_final, y_test_final = loader.transform_data(ori_test, y_test)

    train_dataset = STGCNDataset(ori_train_final, y_train_final)
    val_dataset = STGCNDataset(ori_val_final, y_val_final)
    test_dataset = STGCNDataset(ori_test_final, y_test_final)

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        pin_memory=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=True
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=True
    )

    return train_loader, val_loader, test_loader, loader
