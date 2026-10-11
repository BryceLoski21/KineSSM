import os
import numpy as np
from sklearn.preprocessing import StandardScaler
import torch


class CLSDataLoader:
    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.joint_count = 25
        self.time_steps = 100
        self.ori_channel = 7
        self.num_exercises = 5
        self.scaler_data = StandardScaler()
        self.is_fitted = False

    def _to_numpy(self, x):
        if torch.is_tensor(x):
            return x.detach().cpu().numpy()
        return np.asarray(x)

    def _to_nctv(self, data):
        data = self._to_numpy(data)
        if data.ndim != 4:
            raise ValueError(f"Expected 4D pose array, got shape={data.shape}")

        if (
            data.shape[1] == self.ori_channel
            and data.shape[2] == self.time_steps
            and data.shape[3] == self.joint_count
        ):
            return data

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

    def load_all_data(self):
        all_datas = []
        all_labels = []

        for ex_idx in range(1, self.num_exercises + 1):
            ex_dir = os.path.join(self.data_dir, f'ex{ex_idx}')

            pos_path = os.path.join(ex_dir, 'train_x_pos.npy')
            ori_path = os.path.join(ex_dir, 'train_x_ori.npy')

            if not os.path.exists(pos_path) or not os.path.exists(ori_path):
                print(f"Warning: Missing data files in {ex_dir}, skipping ex{ex_idx}")
                continue

            pos = np.load(pos_path, allow_pickle=True).astype(np.float32)
            ori = np.load(ori_path, allow_pickle=True).astype(np.float32)
            data = np.concatenate([pos, ori], axis=-1).astype(np.float32)

            data = self._to_nctv(data).astype(np.float32, copy=False)

            labels = np.full(data.shape[0], ex_idx - 1, dtype=np.int64)

            all_datas.append(data)
            all_labels.append(labels)
            print(f"  ex{ex_idx}: {data.shape[0]} samples (class {ex_idx - 1})")

        if len(all_datas) == 0:
            raise ValueError("No data loaded from any exercise directory")

        all_datas = np.concatenate(all_datas, axis=0)
        all_labels = np.concatenate(all_labels, axis=0)

        return torch.FloatTensor(all_datas), torch.LongTensor(all_labels)

    def fit_scalers(self, train_data):
        train_data = self._to_nctv(train_data).astype(np.float32, copy=False)
        n, c, t, v = train_data.shape
        train_data_ntvc = np.transpose(train_data, (0, 2, 3, 1))
        train_data_2d = train_data_ntvc.reshape(n * t, v * c)
        self.scaler_data.fit(train_data_2d)

        self.is_fitted = True

    def transform_data(self, data, labels=None):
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
            labels_tensor = torch.LongTensor(labels)
            return torch.FloatTensor(data_normalized), labels_tensor

        return torch.FloatTensor(data_normalized)
