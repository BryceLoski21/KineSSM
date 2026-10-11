import os
import pandas as pd
import numpy as np
import torch

class DataLoader:
    """为STGCN模型加载和处理数据"""
    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.joint_count = 39
        self.time_steps = 189
        self.ori_channel = 3

    def _to_numpy(self, x):
        """将张量转换为numpy数组（保留用于内部处理）"""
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
        """加载原始数据并返回PyTorch张量"""
        ori_correct = pd.read_csv(os.path.join(self.data_dir, 'Correct_data_S10.csv'), header=None).values
        
        labels_correct = pd.read_csv(os.path.join(self.data_dir, 'Correct_score_S10.csv'), header=None).values

        ori_data = ori_correct
        labels = labels_correct

        labels = labels.astype(np.float32)

        # 重塑数据形状为 (样本数, 通道数, 时间步数, 关节数)
        ori_data = ori_data.reshape(-1, self.ori_channel, self.time_steps, self.joint_count)
        
        # 转换为PyTorch张量
        ori_data = torch.FloatTensor(ori_data)
        labels = torch.FloatTensor(labels)
        
        return ori_data, labels
