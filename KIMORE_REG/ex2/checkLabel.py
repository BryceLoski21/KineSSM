import numpy as np
import os


# 检查标签的统计信息
data_dir = "/mnt/d/Code/NewDataset/ex1"
labels = np.load(os.path.join(data_dir, 'train_y.npy'))
print(f"标签统计:")
print(f"  最小值: {labels.min():.4f}")
print(f"  最大值: {labels.max():.4f}")
print(f"  均值: {labels.mean():.4f}")
print(f"  标准差: {labels.std():.4f}")
print(f"  中位数: {np.median(labels):.4f}")

# 如果标签在特定范围（如0-100），就不应该标准化
if 0 <= labels.min() <= 1 and 0 <= labels.max() <= 1:
    print("标签在0-1范围，考虑使用Sigmoid输出")
elif 0 <= labels.min() <= 100 and 0 <= labels.max() <= 100:
    print("标签在0-100范围，保持原始尺度")