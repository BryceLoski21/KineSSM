import os
import time
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

from KineSSM import KineSSM
from Build_Dataset import build_dataset


class TrainingConfig:
    def __init__(self):
        self.data_dir = '/mnt/d/Code/Data and Scores csv'
        self.batch_size = 16
        self.learning_rate = 3e-4
        self.epochs = 100
        self.patience = 20
        self.seed = 42
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.joint_num = 39
        self.in_channels = 3
        self.embed_dim = 128
        self.max_frames = 300
        self.dropout = 0
        self.weight_decay = 5e-4

        self.num_classes = 10

        self.checkpoint_dir = 'checkpoints'
        self.best_ckpt_path = os.path.join(self.checkpoint_dir, 'best.pt')
        self.result_file = 'results.txt'


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(False)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    os.environ['PYTHONHASHSEED'] = str(seed)


def train_epoch(model, train_loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    total_correct = 0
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

        _, predicted = torch.max(outputs, 1)
        total_correct += (predicted == labels).sum().item()
        total_loss += loss.item() * data.size(0)
        total_samples += data.size(0)

    avg_loss = total_loss / max(1, total_samples)
    accuracy = total_correct / max(1, total_samples)
    return avg_loss, accuracy


def validate(model, val_loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for data, labels in val_loader:
            data = data.to(device)
            labels = labels.to(device)

            outputs = model(data)
            loss = criterion(outputs, labels)

            _, predicted = torch.max(outputs, 1)
            total_correct += (predicted == labels).sum().item()
            total_loss += loss.item() * data.size(0)
            total_samples += data.size(0)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / max(1, total_samples)
    accuracy = total_correct / max(1, total_samples)

    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='macro', zero_division=0
    )

    return avg_loss, accuracy, f1


def test(model, test_loader, device, num_classes=10):
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for data, labels in test_loader:
            data = data.to(device)
            labels = labels.to(device)

            outputs = model(data)
            _, predicted = torch.max(outputs, 1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    if len(all_preds) == 0:
        nan_arr = np.full((num_classes,), np.nan, dtype=np.float64)
        return {
            'overall_accuracy': float('nan'),
            'precision_macro': float('nan'),
            'recall_macro': float('nan'),
            'f1_macro': float('nan'),
            'precision_micro': float('nan'),
            'recall_micro': float('nan'),
            'f1_micro': float('nan'),
            'per_class_precision': nan_arr.copy(),
            'per_class_recall': nan_arr.copy(),
            'per_class_f1': nan_arr.copy(),
            'per_class_support': np.zeros((num_classes,), dtype=np.int64),
            'confusion_matrix': np.zeros((num_classes, num_classes), dtype=np.int64),
        }

    overall_accuracy = accuracy_score(all_labels, all_preds)

    precision, recall, f1, support = precision_recall_fscore_support(
        all_labels, all_preds, average=None, labels=range(num_classes), zero_division=0
    )

    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='macro', zero_division=0
    )

    precision_micro, recall_micro, f1_micro, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='micro', zero_division=0
    )

    conf_matrix = confusion_matrix(all_labels, all_preds, labels=range(num_classes))

    return {
        'overall_accuracy': overall_accuracy,
        'precision_macro': precision_macro,
        'recall_macro': recall_macro,
        'f1_macro': f1_macro,
        'precision_micro': precision_micro,
        'recall_micro': recall_micro,
        'f1_micro': f1_micro,
        'per_class_precision': precision,
        'per_class_recall': recall,
        'per_class_f1': f1,
        'per_class_support': support,
        'confusion_matrix': conf_matrix
    }


def save_checkpoint(path: str, model, epoch: int, val_accuracy: float, val_f1: float) -> None:
    torch.save({
        'epoch': epoch,
        'val_accuracy': val_accuracy,
        'val_f1': val_f1,
        'model_state_dict': model.state_dict()
    }, path)


def load_checkpoint(path: str, model, device) -> dict | None:
    if not os.path.exists(path):
        return None
    ckpt = torch.load(path, map_location=device)
    if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
        model.load_state_dict(ckpt['model_state_dict'])
        return ckpt
    model.load_state_dict(ckpt)
    return {'model_state_dict': ckpt}


def print_class_report(test_results, num_classes=10):
    print('\n' + '=' * 60)
    print('Classification Report')
    print('=' * 60)

    print(f"\nOverall Accuracy: {test_results['overall_accuracy']:.4f}")
    print(f"Macro-F1: {test_results['f1_macro']:.4f}")
    print(f"Micro-F1: {test_results['f1_micro']:.4f}")

    print(f"\n{'=' * 60}")
    print('Per-Class Metrics:')
    print(f"{'=' * 60}")
    print(f"{'Class':<10} {'Precision':<12} {'Recall':<12} {'F1':<12} {'Support':<10}")
    print(f"{'-' * 60}")

    for i in range(num_classes):
        print(
            f"{i:<10} "
            f"{test_results['per_class_precision'][i]:<12.4f} "
            f"{test_results['per_class_recall'][i]:<12.4f} "
            f"{test_results['per_class_f1'][i]:<12.4f} "
            f"{test_results['per_class_support'][i]:<10}"
        )

    print(f"\n{'=' * 60}")
    print('Confusion Matrix:')
    print(f"{'=' * 60}")
    print(test_results['confusion_matrix'])


def main():
    config = TrainingConfig()
    seed_everything(config.seed)

    print(f'Device: {config.device}')
    print(f'Dataset: UI-PRMD Classification ({config.num_classes} subjects)')
    print(f'Config: batch={config.batch_size}, lr={config.learning_rate}, epochs={config.epochs}, seed={config.seed}')
    print(f'Model: embed_dim={config.embed_dim}, joint_num={config.joint_num}, max_frames={config.max_frames}, dropout={config.dropout}')

    os.makedirs(config.checkpoint_dir, exist_ok=True)

    print('Loading dataset...')
    train_loader, val_loader, test_loader, _ = build_dataset(
        device=config.device,
        data_dir=config.data_dir,
        batch_size=config.batch_size,
        seed=config.seed,
        num_classes=config.num_classes,
    )
    print(f'Train size: {len(train_loader.dataset)} | Val size: {len(val_loader.dataset)} | Test size: {len(test_loader.dataset)}')

    model = KineSSM(
        joint_num=config.joint_num,
        embed_dim=config.embed_dim,
        max_frames=config.max_frames,
        dropout=config.dropout,
        in_channels=config.in_channels,
        num_classes=config.num_classes,
    ).to(config.device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Params: total={total_params:,} trainable={trainable_params:,}')

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    scheduler = CosineAnnealingLR(optimizer, T_max=config.epochs, eta_min=1e-5)

    best_val_f1 = 0.0
    best_val_accuracy = 0.0
    epochs_no_improve = 0
    start_time = time.time()

    print('Start training...')
    for epoch in range(config.epochs):
        epoch_start = time.time()

        train_loss, train_accuracy = train_epoch(model, train_loader, criterion, optimizer, config.device)
        scheduler.step()
        val_loss, val_accuracy, val_f1 = validate(model, val_loader, criterion, config.device)

        improved = val_f1 > best_val_f1
        if improved:
            best_val_accuracy = val_accuracy
            best_val_f1 = val_f1
            epochs_no_improve = 0
            save_checkpoint(config.best_ckpt_path, model, epoch + 1, val_accuracy, val_f1)
        else:
            epochs_no_improve += 1

        epoch_time = time.time() - epoch_start
        current_lr = optimizer.param_groups[0]['lr']
        print(
            f'Epoch {epoch + 1:03d}/{config.epochs} | '
            f'train_loss={train_loss:.6f} train_acc={train_accuracy:.4f} | '
            f'val_loss={val_loss:.6f} val_acc={val_accuracy:.4f} val_f1={val_f1:.4f} | '
            f'best_val_acc={best_val_accuracy:.4f} best_val_f1={best_val_f1:.4f} | '
            f'no_improve={epochs_no_improve:02d}/{config.patience} | '
            f't={epoch_time:.2f}s | lr={current_lr:.6f}'
        )

        if epochs_no_improve >= config.patience:
            print(f'\nEarly stopping at epoch {epoch + 1} (best_val_f1={best_val_f1:.4f})')
            break

    total_time = time.time() - start_time
    print(f'Training done in {total_time / 60.0:.1f} min')

    ckpt = load_checkpoint(config.best_ckpt_path, model, config.device)
    if ckpt is not None:
        print(f'\nLoaded best checkpoint: {config.best_ckpt_path}')
        print(f'  Best Val Accuracy: {ckpt.get("val_accuracy"):.4f}')
        print(f'  Best Val F1: {ckpt.get("val_f1"):.4f}')

    print('\nTesting...')
    test_results = test(model, test_loader, config.device, config.num_classes)
    print_class_report(test_results, config.num_classes)

    with open(config.result_file, 'w') as f:
        f.write('UI-PRMD Classification Results\n')
        f.write(f'Classes: {config.num_classes}\n')
        f.write(f'Config: batch={config.batch_size}, lr={config.learning_rate}, epochs={config.epochs}, seed={config.seed}\n\n')
        f.write(f'Overall Accuracy: {test_results["overall_accuracy"]:.4f}\n')
        f.write(f'Macro-F1: {test_results["f1_macro"]:.4f}\n')
        f.write(f'Micro-F1: {test_results["f1_micro"]:.4f}\n')

    print(f'\nResults saved to {config.result_file}')


if __name__ == '__main__':
    main()
