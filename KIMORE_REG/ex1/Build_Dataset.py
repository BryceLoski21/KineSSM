import random
import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
import torch
from data_processing import DataLoader

def build_dataset(device, data_dir, batch_size=32, seed=42):
    """Build PyTorch data loaders for STGCN model
    
    Args:
        device (torch.device): Training device (CPU/GPU)
        data_dir (str): Path to data directory
        batch_size (int): Batch size, default 32
        
    Returns:
        tuple: (train_loader, val_loader, test_loader)
    """
    class STGCNDataset(Dataset):
        """Custom dataset for STGCN model"""
        def __init__(self, ori_data, labels):
            self.ori_data = ori_data
            self.labels = labels

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, idx):
            # 调整维度顺序：从 (C, T, V) 到 (T, V, C)
            data = self.ori_data[idx]
            data = data.permute(1, 2, 0)  # 从 (3, 194, 39) 变为 (194, 39, 3)
            return data, self.labels[idx]

    # 加载原始数据（未归一化）
    loader = DataLoader(data_dir)
    ori_data, labels = loader.load_data()

    # 分割数据 (80% 训练, 10% 验证, 10% 测试)
    dataseed = seed
    
    print(f"Split seed: {dataseed}")
    
    # 第一次分割：80% 训练, 20% 临时
    ori_train, ori_temp, y_train, y_temp = train_test_split(
        ori_data, labels,
        test_size=0.2,
        random_state=dataseed,
        shuffle=True
    )
    
    # 第二次分割：50% 验证, 50% 测试从临时数据中
    ori_val, ori_test, y_val, y_test = train_test_split(
        ori_temp, y_temp,
        test_size=0.5,
        random_state=dataseed,
        shuffle=True
    )

    # 在训练集上拟合标准化器
    loader.fit_scalers(ori_train, y_train)
    
    # 分别转换各个数据集
    ori_train, y_train = loader.transform_data(ori_train, y_train)
    ori_val, y_val = loader.transform_data(ori_val, y_val)
    ori_test, y_test = loader.transform_data(ori_test, y_test)

    # 创建数据集
    train_dataset = STGCNDataset(ori_train, y_train)
    val_dataset = STGCNDataset(ori_val, y_val)
    test_dataset = STGCNDataset(ori_test, y_test)

    # 创建数据加载器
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


