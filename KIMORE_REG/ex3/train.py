import os
import time
import random
import math

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

from KineSSM import KineSSM
from Build_Dataset import build_dataset


class TrainingConfig:
    def __init__(self):
        self.data_dir = '/mnt/d/Code/NewDataset/ex3'
        self.batch_size = 16
        self.learning_rate = 3e-4
        self.epochs = 100
        self.patience = 20
        self.seed = 42
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.joint_num = 25
        self.in_channels = 7
        self.embed_dim = 128
        self.dropout = 0
        self.weight_decay = 5e-4

        # Bias toward MAE to directly optimize the printed metric.
        self.smoothl1_weight = 0.3
        self.mae_weight = 0.7

        self.checkpoint_dir = 'checkpoints'
        self.best_ckpt_path = os.path.join(self.checkpoint_dir, 'best.pt')


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Best-effort reproducibility.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    os.environ['PYTHONHASHSEED'] = str(seed)


class HybridLoss(nn.Module):
    def __init__(self, smoothl1_weight: float = 0.3, mae_weight: float = 0.7):
        super().__init__()
        self.smoothl1_weight = smoothl1_weight
        self.mae_weight = mae_weight
        self.smoothl1 = nn.SmoothL1Loss()
        self.mae = nn.L1Loss()

    def forward(self, outputs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        smoothl1_loss = self.smoothl1(outputs, labels)
        mae_loss = self.mae(outputs, labels)
        return self.smoothl1_weight * smoothl1_loss + self.mae_weight * mae_loss


def train_epoch(model, train_loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    total_samples = 0

    for data, labels in train_loader:
        data = data.to(device)
        labels = labels.to(device)

        outputs = model(data)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()

        total_loss += loss.item() * data.size(0)
        total_samples += data.size(0)

    return total_loss / max(1, total_samples)


def validate(model, val_loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_abs_error = 0.0
    total_samples = 0
    total_elems = 0

    with torch.no_grad():
        for data, labels in val_loader:
            data = data.to(device)
            labels = labels.to(device)

            outputs = model(data)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * data.size(0)
            total_samples += data.size(0)
            total_abs_error += torch.sum(torch.abs(outputs - labels)).item()
            total_elems += labels.numel()

    avg_loss = total_loss / max(1, total_samples)
    mae = total_abs_error / max(1, total_elems)
    return avg_loss, mae


def test(model, test_loader, device, eps=1e-8):
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for data, labels in test_loader:
            data = data.to(device)
            labels = labels.to(device)

            outputs = model(data)
            # 展平并收集所有预测和标签
            all_preds.append(outputs.detach().view(-1).cpu())
            all_labels.append(labels.detach().view(-1).cpu())

    if len(all_preds) == 0:
        return float('nan'), float('nan'), float('nan'), float('nan')

    all_preds = torch.cat(all_preds, dim=0)
    all_labels = torch.cat(all_labels, dim=0)

    # 计算MAE
    mae = torch.mean(torch.abs(all_preds - all_labels)).item()
    
    # 计算RMSE
    rmse = torch.sqrt(torch.mean((all_preds - all_labels) ** 2)).item()
    
    # 计算MAPE
    mask = (all_labels.abs() > eps)
    if mask.any():
        mape = torch.mean(torch.abs((all_preds[mask] - all_labels[mask]) / all_labels[mask])).item() * 100.0
    else:
        mape = float('nan')
    
    # 计算斯皮尔曼秩相关系数
    def compute_spearman(preds, labels):
        n = preds.shape[0]
        if n <= 1:
            return float('nan')
        
        # 计算排名（处理相同值的情况）
        def rank_data(x):
            sorted_x, indices = torch.sort(x)
            ranks = torch.arange(1, n+1, dtype=torch.float, device=x.device)
            
            # 处理相同值的排名（取平均排名）
            _, inverse_indices, counts = torch.unique_consecutive(
                sorted_x, return_inverse=True, return_counts=True)
            
            # 为相同值分配平均排名
            group_start = 0
            for count in counts:
                if count > 1:  # 仅当有重复值时处理
                    group_end = group_start + count
                    avg_rank = torch.mean(ranks[group_start:group_end])
                    ranks[group_start:group_end] = avg_rank
                group_start += count
            
            # 恢复原始顺序
            original_ranks = torch.empty_like(ranks)
            original_ranks[indices] = ranks
            return original_ranks

        rank_preds = rank_data(preds)
        rank_labels = rank_data(labels)
        
        # 计算排名差异
        d = rank_preds - rank_labels
        d_sq = torch.sum(d ** 2)
        
        # 斯皮尔曼公式
        spearman = 1.0 - (6 * d_sq) / (n * (n**2 - 1))
        return spearman.item()

    spearman = compute_spearman(all_preds, all_labels)
    
    return mae, rmse, mape, spearman


def save_checkpoint(path: str, model, epoch: int, val_mae: float) -> None:
    torch.save({'epoch': epoch, 'val_mae': val_mae, 'model_state_dict': model.state_dict()}, path)


def load_checkpoint(path: str, model, device) -> dict | None:
    if not os.path.exists(path):
        return None
    ckpt = torch.load(path, map_location=device)
    if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
        model.load_state_dict(ckpt['model_state_dict'])
        return ckpt
    model.load_state_dict(ckpt)
    return {'model_state_dict': ckpt}


def main():
    config = TrainingConfig()
    seed_everything(config.seed)

    print(f'Device: {config.device}')
    print(f'Config: batch={config.batch_size}, lr={config.learning_rate}, epochs={config.epochs}, seed={config.seed}')
    print(f'Model: embed_dim={config.embed_dim}, joint_num={config.joint_num}, dropout={config.dropout}')

    os.makedirs(config.checkpoint_dir, exist_ok=True)

    print('Loading dataset...')
    train_loader, val_loader, test_loader, _ = build_dataset(
        device=config.device,
        data_dir=config.data_dir,
        batch_size=config.batch_size,
        seed=config.seed,
    )
    print(f'Train size: {len(train_loader.dataset)} | Val size: {len(val_loader.dataset)} | Test size: {len(test_loader.dataset)}')

    model = KineSSM(
        joint_num=config.joint_num,
        embed_dim=config.embed_dim,
        dropout=config.dropout,
        in_channels=config.in_channels,
    ).to(config.device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Params: total={total_params:,} trainable={trainable_params:,}')

    criterion = HybridLoss(
        smoothl1_weight=config.smoothl1_weight,
        mae_weight=config.mae_weight,
    )

    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    scheduler = CosineAnnealingLR(optimizer, T_max=config.epochs, eta_min=1e-5)

    best_val_mae = float('inf')
    epochs_no_improve = 0
    start_time = time.time()

    print('Start training...')
    for epoch in range(config.epochs):
        epoch_start = time.time()

        train_loss = train_epoch(model, train_loader, criterion, optimizer, config.device)
        scheduler.step()
        val_loss, val_mae = validate(model, val_loader, criterion, config.device)

        improved = val_mae < (best_val_mae - 1e-6)
        if improved:
            best_val_mae = val_mae
            epochs_no_improve = 0
            save_checkpoint(config.best_ckpt_path, model, epoch + 1, val_mae)
        else:
            epochs_no_improve += 1

        epoch_time = time.time() - epoch_start
        current_lr = optimizer.param_groups[0]['lr']
        print(
            f'Epoch {epoch + 1:03d}/{config.epochs} | '
            f'train_loss={train_loss:.6f} | val_loss={val_loss:.6f} | val_mae={val_mae:.6f} | '
            f'best_val_mae={best_val_mae:.6f} | '
            f'no_improve={epochs_no_improve:02d}/{config.patience} | '
            f't={epoch_time:.2f}s | lr={current_lr:.6f}'
        )

        if epochs_no_improve >= config.patience:
            print(f'Early stopping at epoch {epoch + 1} (best_val_mae={best_val_mae:.6f})')
            break

    total_time = time.time() - start_time
    print(f'Training done in {total_time / 60.0:.1f} min')

    ckpt = load_checkpoint(config.best_ckpt_path, model, config.device)
    if ckpt is not None:
        best_val_mae = ckpt.get('val_mae')
        print(f'Loaded best checkpoint: {config.best_ckpt_path} (val_mae={best_val_mae})')
    else:
        print('No checkpoint found; testing last epoch weights')

    print('Testing...')
    test_mae, test_rmse, test_mape, test_spearman = test(model, test_loader, config.device)
    print('Test results (normalized label space):')
    print(f'  MAE      = {test_mae:.4f}')
    print(f'  RMSE     = {test_rmse:.4f}')
    mape_str = f'{test_mape:.2f}%' if test_mape is not None and not np.isnan(test_mape) else 'N/A'
    spearman_str = f'{test_spearman:.4f}' if test_spearman is not None and not np.isnan(test_spearman) else 'N/A'
    print(f'  MAPE     = {mape_str}')
    print(f'  Spearman = {spearman_str}')

    with open('results.txt', 'w') as f:
        f.write(f'Regression Results\n')
        f.write(f'Data dir: {config.data_dir}\n')
        f.write(f'Config: batch={config.batch_size}, lr={config.learning_rate}, epochs={config.epochs}, seed={config.seed}\n\n')
        f.write(f'MAE:      {test_mae:.4f}\n')
        f.write(f'RMSE:     {test_rmse:.4f}\n')
        f.write(f'MAPE:     {mape_str}\n')
        f.write(f'Spearman: {spearman_str}\n')
    print(f'Results saved to results.txt')


if __name__ == '__main__':
    main()