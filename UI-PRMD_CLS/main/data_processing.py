import os
import pandas as pd
import numpy as np
import torch


class CLSDataLoader:
    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.joint_count = 39
        self.ori_channel = 3
        self.num_subjects = 10
        self.max_frames = None

        # UI-PRMD 各 subject 的实际时间步（显式指定，不依赖推断）
        self.subject_time_steps = {
            1: 240, 2: 194, 3: 213, 4: 250, 5: 264,
            6: 170, 7: 231, 8: 192, 9: 192, 10: 189
        }

    def load_all_data(self):
        subject_datas = []
        subject_labels = []
        subject_time_steps = []

        for subject_idx in range(1, self.num_subjects + 1):
            data_file = os.path.join(self.data_dir, f'Correct_data_S{subject_idx}.csv')

            if not os.path.exists(data_file):
                print(f"Warning: Missing data file {data_file}, skipping S{subject_idx}")
                continue

            ori_data = pd.read_csv(data_file, header=None).values
            total_elements = ori_data.size

            t = self.subject_time_steps.get(subject_idx)
            if t is None:
                print(f"Warning: No time steps configured for S{subject_idx}, skipping")
                continue

            # 验证 total_elements 能被 (C, T, V) 整除
            expected = self.ori_channel * t * self.joint_count
            if total_elements % expected != 0:
                print(f"Warning: S{subject_idx} total_elements={total_elements} not divisible by C*T*V={expected}, skipping")
                continue

            ori_data = ori_data.reshape(-1, self.ori_channel, t, self.joint_count)
            ori_data = ori_data.astype(np.float32)

            labels = np.full(ori_data.shape[0], subject_idx - 1, dtype=np.int64)

            subject_datas.append(ori_data)
            subject_labels.append(labels)
            subject_time_steps.append(t)
            print(f"  S{subject_idx}: {ori_data.shape[0]} samples, T={t} (class {subject_idx - 1})")

        if len(subject_datas) == 0:
            raise ValueError("No data loaded from any subject file")

        max_t = max(subject_time_steps)
        self.max_frames = max_t
        print(f"\nMax time steps across subjects: {max_t}")

        padded_datas = []
        for ori_data, t in zip(subject_datas, subject_time_steps):
            if t < max_t:
                n, c, _, v = ori_data.shape
                padded = np.zeros((n, c, max_t, v), dtype=np.float32)
                padded[:, :, :t, :] = ori_data
                padded_datas.append(padded)
                print(f"  Padded from T={t} to T={max_t}")
            else:
                padded_datas.append(ori_data)

        all_datas = np.concatenate(padded_datas, axis=0)
        all_labels = np.concatenate(subject_labels, axis=0)

        return torch.FloatTensor(all_datas), torch.LongTensor(all_labels)
