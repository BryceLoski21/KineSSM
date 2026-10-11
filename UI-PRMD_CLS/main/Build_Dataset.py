import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
import torch
from data_processing import CLSDataLoader


def build_dataset(device, data_dir, batch_size=32, seed=42, num_classes=10):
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

    print("Loading all subject data...")
    ori_data, labels = loader.load_all_data()

    print(f"\nTotal samples: {len(labels)} (class dist: {torch.bincount(labels).tolist()})")

    dataseed = seed

    try:
        ori_train, ori_temp, y_train, y_temp = train_test_split(
            ori_data, labels,
            test_size=0.2,
            random_state=dataseed,
            shuffle=True,
            stratify=labels
        )
    except ValueError as e:
        print(f"\nWarning: stratified split failed ({e}); fallback to non-stratified split.")
        ori_train, ori_temp, y_train, y_temp = train_test_split(
            ori_data, labels,
            test_size=0.2,
            random_state=dataseed,
            shuffle=True,
            stratify=None
        )

    try:
        ori_val, ori_test, y_val, y_test = train_test_split(
            ori_temp, y_temp,
            test_size=0.5,
            random_state=dataseed,
            shuffle=True,
            stratify=y_temp
        )
    except ValueError as e:
        print(f"\nWarning: stratified split failed ({e}); fallback to non-stratified split.")
        ori_val, ori_test, y_val, y_test = train_test_split(
            ori_temp, y_temp,
            test_size=0.5,
            random_state=dataseed,
            shuffle=True,
            stratify=None
        )

    print(f"\nActual splits:")
    print(f"Train: {len(y_train)} (class dist: {torch.bincount(y_train).tolist()})")
    print(f"Val: {len(y_val)} (class dist: {torch.bincount(y_val).tolist()})")
    print(f"Test: {len(y_test)} (class dist: {torch.bincount(y_test).tolist()})")

    if not torch.is_tensor(ori_train):
        ori_train = torch.FloatTensor(ori_train)
        ori_val = torch.FloatTensor(ori_val)
        ori_test = torch.FloatTensor(ori_test)

    train_dataset = STGCNDataset(ori_train, y_train)
    val_dataset = STGCNDataset(ori_val, y_val)
    test_dataset = STGCNDataset(ori_test, y_test)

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
