import random
import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
import torch
from data_processing import CVDataLoader


def _load_actions(loader, benchmark, num_classes, fold, part):
    datas = []
    labels = []
    print(f"\nLoading fold {fold} ({part}):")
    for action in range(1, num_classes + 1):
        try:
            ori, _ = loader.load_data(
                benchmark=benchmark, action=action, fold=fold, part=part
            )
            y = torch.full((ori.shape[0],), action - 1, dtype=torch.long)
            datas.append(ori)
            labels.append(y)
            print(f"  Action {action}: {part}={len(y)} (class {action-1})")
        except FileNotFoundError as e:
            print(f"  Warning: {e}")
            print(f"  Skipping action {action} in fold {fold} ({part})")
    if len(datas) == 0:
        return None, None
    return torch.cat(datas, dim=0), torch.cat(labels, dim=0)


def _load_actions_multi_folds(loader, benchmark, num_classes, folds, part):
    all_datas = []
    all_labels = []
    for fold in folds:
        datas, labels = _load_actions(loader, benchmark, num_classes, fold, part)
        if datas is not None:
            all_datas.append(datas)
            all_labels.append(labels)
    if len(all_datas) == 0:
        return None, None
    return torch.cat(all_datas, dim=0), torch.cat(all_labels, dim=0)


def build_dataset(device, data_dir, benchmark='cv_cs', folds=None, train_folds=None, test_fold=None, batch_size=32, seed=42, num_classes=6):

    class STGCNDataset(Dataset):
        """自定义 STGCN 模型数据集"""
        def __init__(self, ori_data, labels):
            self.ori_data = ori_data
            self.labels = labels

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, idx):
            data = self.ori_data[idx]
            data = data.permute(1, 2, 0)  # (C, T, V) -> (T, V, C)
            return data, self.labels[idx]

    loader = CVDataLoader(data_dir)
    
    # 默认使用fold 1
    if folds is None:
        folds = ['1']

    # -------------------------
    # Mode 1: Official CV split
    # -------------------------
    if test_fold is not None:
        if train_folds is None:
            raise ValueError(
                "5折交叉验证模式需要同时传入 train_folds 和 test_fold。"
                "例如: train_folds=['1','2','3','4'], test_fold='5'"
            )

        ori_train_all, labels_train_all = _load_actions_multi_folds(
            loader, benchmark, num_classes, train_folds, part='train'
        )
        ori_test_all, labels_test_all = _load_actions(
            loader, benchmark, num_classes, test_fold, part='eval'
        )

        if ori_train_all is None or labels_train_all is None:
            raise ValueError(f"No training data loaded for folds {train_folds}")
        if ori_test_all is None or labels_test_all is None:
            raise ValueError(f"No test data loaded for fold {test_fold}")

        print(f"\nTotal samples (5-fold CV, test fold {test_fold}, train folds {train_folds}):")
        print(f"  Train pool (merged train_data): {len(labels_train_all)} (class dist: {torch.bincount(labels_train_all).tolist()})")
        print(f"  Test set (eval_data from fold {test_fold}): {len(labels_test_all)} (class dist: {torch.bincount(labels_test_all).tolist()})")

        dataseed = seed

        try:
            ori_train_split, ori_val, y_train_split, y_val = train_test_split(
                ori_train_all, labels_train_all,
                test_size=0.2,
                random_state=dataseed,
                shuffle=True,
                stratify=labels_train_all,
            )
        except ValueError as e:
            print(f"\nWarning: stratified split failed ({e}); fallback to non-stratified split.")
            ori_train_split, ori_val, y_train_split, y_val = train_test_split(
                ori_train_all, labels_train_all,
                test_size=0.2,
                random_state=dataseed,
                shuffle=True,
                stratify=None,
            )

        ori_test = ori_test_all
        y_test = labels_test_all

        print(f"\nActual splits (5-fold CV, test fold {test_fold}):")
        print(f"Train: {len(y_train_split)} (class dist: {torch.bincount(y_train_split).tolist()})")
        print(f"Val: {len(y_val)} (class dist: {torch.bincount(y_val).tolist()})")
        print(f"Test: {len(y_test)} (class dist: {torch.bincount(y_test).tolist()})")

        loader.fit_scalers(ori_train_split)

        ori_train_final, y_train_final = loader.transform_data(ori_train_split, y_train_split)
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
    
    # 合并所有fold和所有6个动作的数据
    all_train_data = []
    all_train_labels = []
    all_eval_data = []
    all_eval_labels = []
    
    for fold in folds:
        print(f"\nLoading fold {fold} (train):")
        for action in range(1, num_classes + 1):
            try:
                # 加载官方训练数据
                ori_train, _ = loader.load_data(
                    benchmark=benchmark, action=action, fold=fold, part='train'
                )
                # 创建类别标签（action-1 转换为 0-5）
                labels_train = torch.full((ori_train.shape[0],), action - 1, dtype=torch.long)
                all_train_data.append(ori_train)
                all_train_labels.append(labels_train)
                
                # 加载官方评估数据
                ori_eval, _ = loader.load_data(
                    benchmark=benchmark, action=action, fold=fold, part='eval'
                )
                # 创建类别标签
                labels_eval = torch.full((ori_eval.shape[0],), action - 1, dtype=torch.long)
                all_eval_data.append(ori_eval)
                all_eval_labels.append(labels_eval)
                
                print(f"  Action {action}: train={len(labels_train)}, eval={len(labels_eval)} (class {action-1})")
                
            except FileNotFoundError as e:
                print(f"  Warning: {e}")
                print(f"  Skipping action {action} in fold {fold}")
    
    if len(all_train_data) == 0:
        raise ValueError("No data loaded for any action")
    
    # 合并所有fold和所有动作的训练集和评估集
    ori_train_all = torch.cat(all_train_data, dim=0)
    labels_train_all = torch.cat(all_train_labels, dim=0)
    ori_eval_all = torch.cat(all_eval_data, dim=0)
    labels_eval_all = torch.cat(all_eval_labels, dim=0)
    
    print(f"\nTotal training samples (folds {folds}):")
    print(f"  Official train: {len(labels_train_all)} (class dist: {torch.bincount(labels_train_all).tolist()})")
    print(f"  Official eval: {len(labels_eval_all)} (class dist: {torch.bincount(labels_eval_all).tolist()})")

    # 如果指定了test_fold，使用test_fold的数据作为测试集
    if test_fold is not None:
        print(f"\nLoading test fold {test_fold}:")
        test_train_data = []
        test_train_labels = []
        test_eval_data = []
        test_eval_labels = []
        
        for action in range(1, num_classes + 1):
            try:
                # 加载测试fold的训练数据
                ori_test_train, _ = loader.load_data(
                    benchmark=benchmark, action=action, fold=test_fold, part='train'
                )
                labels_test_train = torch.full((ori_test_train.shape[0],), action - 1, dtype=torch.long)
                test_train_data.append(ori_test_train)
                test_train_labels.append(labels_test_train)
                
                # 加载测试fold的评估数据
                ori_test_eval, _ = loader.load_data(
                    benchmark=benchmark, action=action, fold=test_fold, part='eval'
                )
                labels_test_eval = torch.full((ori_test_eval.shape[0],), action - 1, dtype=torch.long)
                test_eval_data.append(ori_test_eval)
                test_eval_labels.append(labels_test_eval)
                
                print(f"  Action {action}: train={len(labels_test_train)}, eval={len(labels_test_eval)} (class {action-1})")
                
            except FileNotFoundError as e:
                print(f"  Warning: {e}")
                print(f"  Skipping action {action} in test fold {test_fold}")
        
        # 合并测试fold的所有数据
        ori_test_all = torch.cat(test_train_data + test_eval_data, dim=0)
        labels_test_all = torch.cat(test_train_labels + test_eval_labels, dim=0)
        
        print(f"\nTotal test samples (fold {test_fold}):")
        print(f"  Test: {len(labels_test_all)} (class dist: {torch.bincount(labels_test_all).tolist()})")
    else:
        # 默认使用训练folds的eval数据作为测试集
        ori_test_all = ori_eval_all
        labels_test_all = labels_eval_all

    dataseed = seed
    
    # 仅从官方train中划分20%作为验证集，官方eval作为测试集
    ori_train_split, ori_val, y_train_split, y_val = train_test_split(
        ori_train_all, labels_train_all,
        test_size=0.2,
        random_state=dataseed,
        shuffle=True,
        stratify=labels_train_all  # 分层采样
    )
    
    # 测试集
    ori_test = ori_test_all
    y_test = labels_test_all

    print(f"\nActual splits:")
    print(f"Train: {len(y_train_split)} (class dist: {torch.bincount(y_train_split).tolist()})")
    print(f"Val: {len(y_val)} (class dist: {torch.bincount(y_val).tolist()})")
    print(f"Test: {len(y_test)} (class dist: {torch.bincount(y_test).tolist()})")

    # 仅使用训练数据拟合标准化器
    loader.fit_scalers(ori_train_split)
    
    # 转换数据（仅标准化特征，不标准化标签）
    ori_train_final, y_train_final = loader.transform_data(ori_train_split, y_train_split)
    ori_val_final, y_val_final = loader.transform_data(ori_val, y_val)
    ori_test_final, y_test_final = loader.transform_data(ori_test, y_test)

    # 创建数据集
    train_dataset = STGCNDataset(ori_train_final, y_train_final)
    val_dataset = STGCNDataset(ori_val_final, y_val_final)
    test_dataset = STGCNDataset(ori_test_final, y_test_final)

    # 创建DataLoader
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


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Build Classification Dataset for STGCN')
    parser.add_argument('--data_dir', default='/mnt/d/Code/EHE/egcnplusplus/EHE_dataset/elderlyhome',
                        help='Path to elderlyhome data directory')
    parser.add_argument('--benchmark', default='cv_cs', choices=['cv_cs', 'cv_rd'],
                        help='Cross-validation benchmark')
    parser.add_argument('--folds', nargs='+', default=['1'],
                        help='Fold number(s) for Mode 2, e.g., --folds 1 2 3')
    parser.add_argument('--train_folds', nargs='+', default=None,
                        help='Training fold number(s) for 5-fold CV, e.g., --train_folds 1 2 3 4')
    parser.add_argument('--test_fold', default=None, choices=['1', '2', '3', '4', '5'],
                        help='Held-out test fold for 5-fold CV')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='Device to use')
    
    args = parser.parse_args()

    device = torch.device(args.device)

    train_loader, val_loader, test_loader, loader = build_dataset(
        device=device,
        data_dir=args.data_dir,
        benchmark=args.benchmark,
        folds=args.folds,
        train_folds=args.train_folds,
        test_fold=args.test_fold,
        batch_size=args.batch_size,
        seed=args.seed
    )

    print(f"\nDataLoader info:")
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches: {len(val_loader)}")
    print(f"  Test batches: {len(test_loader)}")

    for batch_data, batch_labels in train_loader:
        print(f"\nSample batch:")
        print(f"  Data shape: {batch_data.shape}")
        print(f"  Labels shape: {batch_labels.shape}")
        print(f"  Labels range: [{batch_labels.min()}, {batch_labels.max()}]")
        print(f"  Device: {batch_data.device}")
        break

    print("\nDataset build successfully!")
