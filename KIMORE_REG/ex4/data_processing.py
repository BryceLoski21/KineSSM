import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import torch

class DataLoader:
    """为STGCN模型加载和处理位置和方向数据"""
    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.joint_count = 25
        self.time_steps = 100
        self.ori_channel = 7
        self.scaler_data = StandardScaler()  # 数据标准化器
        self.scaler_label = StandardScaler()  # 新增标签标准化器
        self.is_fitted = False
        

    def _to_numpy(self, x):
        if torch.is_tensor(x):
            return x.detach().cpu().numpy()
        return np.asarray(x)

    def _to_nctv(self, data):
        """Ensure pose data is shaped as (N, C, T, V)."""
        data = self._to_numpy(data)
        if data.ndim != 4:
            raise ValueError(f"Expected 4D pose array, got shape={data.shape}")

        # Already (N, C, T, V)
        if (
            data.shape[1] == self.ori_channel
            and data.shape[2] == self.time_steps
            and data.shape[3] == self.joint_count
        ):
            return data

        # Raw (N, T, V, C) -> (N, C, T, V)
        if (
            data.shape[1] == self.time_steps
            and data.shape[2] == self.joint_count
            and data.shape[3] == self.ori_channel
        ):
            return np.transpose(data, (0, 3, 1, 2))

        raise ValueError(
            f"Unexpected pose shape={data.shape}. Expected (N,{self.time_steps},{self.joint_count},{self.ori_channel})"
            f" or (N,{self.ori_channel},{self.time_steps},{self.joint_count})."
        )
    def load_data(self):
        # Load position + orientation features
        pos = np.load(os.path.join(self.data_dir, 'train_x_pos.npy'), allow_pickle=True).astype(np.float32)
        ori = np.load(os.path.join(self.data_dir, 'train_x_ori.npy'), allow_pickle=True).astype(np.float32)
        ori_correct = np.concatenate([pos, ori], axis=-1).astype(np.float32)
        labels_correct = np.load(os.path.join(self.data_dir, 'train_y.npy'), allow_pickle=True).astype(np.float32)

        ori_data = ori_correct
        labels = labels_correct

        # 重塑数据形状
        ori_data = self._to_nctv(ori_data).astype(np.float32, copy=False)
        
        return torch.FloatTensor(ori_data), torch.FloatTensor(labels)
    
    def fit_scalers(self, train_data, train_labels):
        """在训练集上拟合标准化器"""
        # 拟合数据标准化器
        train_data = self._to_nctv(train_data).astype(np.float32, copy=False)
        n, c, t, v = train_data.shape
        train_data_ntvc = np.transpose(train_data, (0, 2, 3, 1))  # (N, T, V, C)
        train_data_2d = train_data_ntvc.reshape(n * t, v * c)
        self.scaler_data.fit(train_data_2d)
        
        # 拟合标签标准化器
        train_labels = self._to_numpy(train_labels).astype(np.float32, copy=False)
        train_labels_2d = train_labels.reshape(-1, 1) if train_labels.ndim == 1 else train_labels
        self.scaler_label.fit(train_labels_2d)
        
        self.is_fitted = True
    
    def transform_data(self, data, labels):
        """使用已拟合的标准化器转换数据"""
        if not self.is_fitted:
            raise ValueError("Scalers must be fitted first using fit_scalers()")
        
        # 转换数据
        data = self._to_nctv(data).astype(np.float32, copy=False)
        n, c, t, v = data.shape
        data_ntvc = np.transpose(data, (0, 2, 3, 1))  # (N, T, V, C)
        data_2d = data_ntvc.reshape(n * t, v * c)
        data_scaled = self.scaler_data.transform(data_2d)
        data_normalized_ntvc = data_scaled.reshape(n, t, v, c)
        data_normalized = np.transpose(data_normalized_ntvc, (0, 3, 1, 2))  # (N, C, T, V)
        
        # 转换标签
        labels = self._to_numpy(labels).astype(np.float32, copy=False)
        label_shape = labels.shape
        labels_2d = labels.reshape(-1, 1) if labels.ndim == 1 else labels
        labels_scaled = self.scaler_label.transform(labels_2d)
        labels_normalized = labels_scaled.reshape(label_shape)
        
        return torch.FloatTensor(data_normalized), torch.FloatTensor(labels_normalized)


