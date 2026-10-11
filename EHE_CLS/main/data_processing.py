import os
import pickle
import numpy as np
from sklearn.preprocessing import StandardScaler
import torch


class CVDataLoader:
    """为 cv_cs/cv_rd 交叉验证数据加载和处理骨架数据（分类版本）"""
    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.joint_count = 25
        self.time_steps = 221
        self.channel = 6  # 3位置(x,y,z) + 3方向(ori_x,ori_y,ori_z)
        self.scaler_data = StandardScaler()
        self.is_fitted = False

    def _to_numpy(self, x):
        if torch.is_tensor(x):
            return x.detach().cpu().numpy()
        return np.asarray(x)

    def _to_nctv(self, data):
        """Ensure pose data is shaped as (N, C, T, V).
        
        Supports both 5D (N, C, T, V, M) and 4D (N, C, T, V) input.
        For 5D input, automatically squeezes the body dimension M.
        """
        data = self._to_numpy(data)
        
        if data.ndim == 5:
            if data.shape[4] == 1:
                data = data.squeeze(axis=4)
            else:
                raise ValueError(f"Expected body dimension M=1, got shape={data.shape}")
        
        if data.ndim != 4:
            raise ValueError(f"Expected 4D pose array after squeeze, got shape={data.shape}")

        if (
            data.shape[1] == self.channel
            and data.shape[2] == self.time_steps
            and data.shape[3] == self.joint_count
        ):
            return data

        if (
            data.shape[1] == self.time_steps
            and data.shape[2] == self.joint_count
            and data.shape[3] == self.channel
        ):
            return np.transpose(data, (0, 3, 1, 2))

        raise ValueError(
            f"Unexpected pose shape={data.shape}. Expected (N,{self.time_steps},{self.joint_count},{self.channel})"
            f" or (N,{self.channel},{self.time_steps},{self.joint_count})."
        )

    def load_data(self, benchmark, action, fold, part):
        """加载指定 benchmark, action, fold, part 的数据
        
        同时加载 xyz 和 ang 数据，在通道维度拼接为 6 通道。
        
        Args:
            benchmark (str): 'cv_cs' 或 'cv_rd'
            action (int): 动作类别 (1-6)
            fold (str): fold 编号 ('1'-'5')
            part (str): 'train' 或 'eval'
            
        Returns:
            tuple: (data, labels) - data shape: (N, 6, T, V), labels: 整数类别索引 (0-5)
        """
        xyz_path = os.path.join(self.data_dir, benchmark, 'xyz', str(action), fold)
        ang_path = os.path.join(self.data_dir, benchmark, 'ang', str(action), fold)

        xyz_file = os.path.join(xyz_path, f'{part}_data.npy')
        ang_file = os.path.join(ang_path, f'{part}_data.npy')
        label_file = os.path.join(ang_path, f'{part}_label.pkl')

        if not os.path.exists(xyz_file):
            raise FileNotFoundError(f"XYZ data file not found: {xyz_file}")
        if not os.path.exists(ang_file):
            raise FileNotFoundError(f"ANG data file not found: {ang_file}")
        if not os.path.exists(label_file):
            raise FileNotFoundError(f"Label file not found: {label_file}")

        xyz_data = np.load(xyz_file, allow_pickle=True).astype(np.float32)
        ang_data = np.load(ang_file, allow_pickle=True).astype(np.float32)
        
        data = np.concatenate([xyz_data, ang_data], axis=1)
        
        # 加载原始标签，然后转换为类别索引 (action-1)
        with open(label_file, 'rb') as f:
            _, labels = pickle.load(f)
        
        # 分类任务：将标签转换为整数类别索引 (0-5)
        # action编号为1-6，转换为0-5
        labels = np.array(labels).astype(np.int64)
        labels = np.full_like(labels, action - 1, dtype=np.int64)

        data = self._to_nctv(data).astype(np.float32, copy=False)

        return torch.FloatTensor(data), torch.LongTensor(labels)

    def fit_scalers(self, train_data):
        """在训练集上拟合标准化器（仅标准化特征，不标准化标签）"""
        train_data = self._to_nctv(train_data).astype(np.float32, copy=False)
        n, c, t, v = train_data.shape
        train_data_ntvc = np.transpose(train_data, (0, 2, 3, 1))
        train_data_2d = train_data_ntvc.reshape(n * t, v * c)
        self.scaler_data.fit(train_data_2d)

        self.is_fitted = True

    def transform_data(self, data, labels=None):
        """使用已拟合的标准化器转换数据（分类版本：不标准化标签）"""
        if not self.is_fitted:
            raise ValueError("Scalers must be fitted first using fit_scalers()")

        data = self._to_nctv(data).astype(np.float32, copy=False)
        n, c, t, v = data.shape
        data_ntvc = np.transpose(data, (0, 2, 3, 1))
        data_2d = data_ntvc.reshape(n * t, v * c)
        data_scaled = self.scaler_data.transform(data_2d)
        data_normalized_ntvc = data_scaled.reshape(n, t, v, c)
        data_normalized = np.transpose(data_normalized_ntvc, (0, 3, 1, 2))

        if labels is not None:
            # 分类任务：直接转换为LongTensor，不进行标准化
            labels_tensor = torch.LongTensor(labels)
            return torch.FloatTensor(data_normalized), labels_tensor
        
        return torch.FloatTensor(data_normalized)
