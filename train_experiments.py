"""
MammoScan AI - Task 3: Controlled Training Improvement Experiments
Evaluates hyperparameter and algorithmic improvements on ConvNeXt-Tiny:
  - Exp 1: Class-Weighted BCE Loss (pos_weight=1.27) with standard shuffled sampling
  - Exp 2: Focal Loss (gamma=2.0, alpha=0.55) to focus on subtle lesion margins
  - Exp 3: Optimized ConvNeXt-Tiny (Tuned LR 1.5e-4, head 2e-3, wd 0.01, 8 epochs, mild affine augmentation)
Compares all variants against baseline on identical patient splits.
"""

import os
import sys
import time
import json
import random
import pandas as pd
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
import timm
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, roc_curve, brier_score_loss
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

class ImprovedMammoDataset(Dataset):
    def __init__(self, df, is_train=True, use_affine=False):
        self.df = df.reset_index(drop=True)
        self.is_train = is_train
        self.use_affine = use_affine
        self.paths = self.df['preprocessed_path'].tolist()
        self.targets = self.df['binary_target'].tolist()

        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        target = float(self.targets[idx])

        img = cv2.imread(path)
        if img is None:
            raise FileNotFoundError(f"Missing cached file: {path}")

        # In cached PNG: ch0=Norm, ch1=CLAHE, ch2=HighPass
        # We use the winning Experiment B multichannel representation
        ch_norm = img[:, :, 0]
        ch_clahe = img[:, :, 1]
        ch_highpass = img[:, :, 2]
        stacked = np.stack([ch_norm, ch_clahe, ch_highpass], axis=-1)

        float_img = stacked.astype(np.float32) / 255.0

        if self.is_train:
            # Random horizontal flip
            if random.random() > 0.5:
                float_img = np.fliplr(float_img).copy()
            # Random brightness & contrast jitter
            if random.random() > 0.5:
                alpha = random.uniform(0.92, 1.08)
                beta = random.uniform(-0.04, 0.04)
                float_img = np.clip(alpha * float_img + beta, 0.0, 1.0)
            # Mild affine rotation if enabled
            if self.use_affine and random.random() > 0.5:
                angle = random.uniform(-8.0, 8.0)
                h, w = float_img.shape[:2]
                M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
                float_img = cv2.warpAffine(float_img, M, (w, h), borderMode=cv2.BORDER_REFLECT)

        # Normalize with ImageNet stats
        float_img = (float_img - self.mean) / self.std
        tensor = torch.from_numpy(float_img.transpose(2, 0, 1)).float()
        return tensor, torch.tensor(target, dtype=torch.float32)


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.55, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-bce_loss)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        focal_loss = alpha_t * (1 - pt) ** self.gamma * bce_loss
        if self.reduction == 'mean':
            return focal_loss.mean()
        return focal_loss.sum()


def compute_metrics(y_true, y_prob):
    y_true = np.array(y_true)
    y_prob = np.array(y_prob)
    y_pred = (y_prob >= 0.5).astype(int)

    acc = accuracy_score(y_true, y_pred)
    brier = brier_score_loss(y_true, y_prob)
    try:
        auroc = roc_auc_score(y_true, y_prob)
    except Exception:
        auroc = 0.5
    try:
        pr_auc = average_precision_score(y_true, y_prob)
    except Exception:
        pr_auc = float(np.mean(y_true))

    try:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        idx = np.where(fpr <= 0.10)[0]
        sens_at_90_spec = float(tpr[idx[-1]]) if len(idx) > 0 else 0.0
    except Exception:
        sens_at_90_spec = 0.0

    return acc, auroc, pr_auc, sens_at_90_spec, brier


def run_experiment(exp_name, exp_cfg, train_df, val_df, device):
    print("\n" + "="*75)
    print(f"RUNNING TRAINING EXPERIMENT: {exp_name}")
    print(f"Configuration: {exp_cfg}")
    print("="*75)

    set_seed(42)

    # Datasets
    use_affine = exp_cfg.get('use_affine', False)
    train_ds = ImprovedMammoDataset(train_df, is_train=True, use_affine=use_affine)
    val_ds = ImprovedMammoDataset(val_df, is_train=False, use_affine=False)

    # Sampling strategy
    if exp_cfg.get('sampler', 'weighted') == 'weighted':
        targets = train_df['binary_target'].values
        class_counts = np.bincount(targets)
        class_weights = 1.0 / np.maximum(class_counts, 1)
        sample_weights = class_weights[targets]
        sampler = WeightedRandomSampler(
            weights=torch.DoubleTensor(sample_weights),
            num_samples=exp_cfg['samples_per_epoch'],
            replacement=True
        )
        train_loader = DataLoader(train_ds, batch_size=exp_cfg['batch_size'], sampler=sampler, num_workers=0)
    else:
        # Standard shuffled sampling
        train_loader = DataLoader(train_ds, batch_size=exp_cfg['batch_size'], shuffle=True, num_workers=0)

    val_loader = DataLoader(val_ds, batch_size=exp_cfg['batch_size'], shuffle=False, num_workers=0)

    # Model
    model = timm.create_model('convnext_tiny', pretrained=True, num_classes=1).to(device)

    # Separate parameters
    classifier = model.get_classifier()
    head_ids = set(id(p) for p in classifier.parameters())
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids and p.requires_grad]
    head_params = [p for p in model.parameters() if id(p) in head_ids and p.requires_grad]

    optimizer = torch.optim.AdamW([
        {'params': backbone_params, 'lr': exp_cfg['backbone_lr'], 'weight_decay': exp_cfg['weight_decay']},
        {'params': head_params, 'lr': exp_cfg['head_lr'], 'weight_decay': exp_cfg['weight_decay']}
    ])

    # Loss function
    loss_type = exp_cfg.get('loss_type', 'bce')
    if loss_type == 'weighted_bce':
        # pos_weight = num_neg / num_pos = 1217 / 958 = 1.27
        pos_weight = torch.tensor([1217.0 / 958.0]).to(device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    elif loss_type == 'focal':
        criterion = FocalLoss(alpha=0.55, gamma=2.0)
    else:
        criterion = nn.BCEWithLogitsLoss()

    total_epochs = exp_cfg['max_epochs']
    warmup_epochs = 1
    warmup_sched = LinearLR(optimizer, start_factor=0.1, total_iters=warmup_epochs)
    cosine_sched = CosineAnnealingLR(optimizer, T_max=max(1, total_epochs - warmup_epochs), eta_min=1e-6)
    scheduler = SequentialLR(optimizer, schedulers=[warmup_sched, cosine_sched], milestones=[warmup_epochs])

    best_val_auroc = -1.0
    best_epoch = -1
    best_metrics = {}
    best_weights_path = f"outputs/experiments/{exp_name}_best.pt"
    history = {'epoch': [], 'train_loss': [], 'val_loss': [], 'val_auroc': [], 'val_prauc': [], 'val_acc': [], 'sens_90': []}

    for epoch in range(total_epochs):
        t0 = time.time()
        model.train()
        tr_loss_total, tr_preds, tr_targets = 0.0, [], []

        for images, targs in train_loader:
            images, targs = images.to(device), targs.to(device)
            optimizer.zero_grad()
            out = model(images).squeeze(-1)
            loss = criterion(out, targs)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            tr_loss_total += loss.item() * len(targs)
            tr_preds.extend(torch.sigmoid(out).detach().cpu().numpy())
            tr_targets.extend(targs.cpu().numpy())

        scheduler.step()
        tr_loss = tr_loss_total / len(tr_targets)
        tr_acc, tr_auroc, _, _, _ = compute_metrics(tr_targets, tr_preds)

        # Validation
        model.eval()
        val_loss_total, val_preds, val_targets = 0.0, [], []
        with torch.no_grad():
            for images, targs in val_loader:
                images, targs = images.to(device), targs.to(device)
                out = model(images).squeeze(-1)
                loss = criterion(out, targs)
                val_loss_total += loss.item() * len(targs)
                val_preds.extend(torch.sigmoid(out).cpu().numpy())
                val_targets.extend(targs.cpu().numpy())

        val_loss = val_loss_total / len(val_targets)
        val_acc, val_auroc, val_prauc, val_sens90, val_brier = compute_metrics(val_targets, val_preds)

        t_ep = time.time() - t0
        print(f"  Ep {epoch+1:02d}/{total_epochs:02d} ({t_ep:.1f}s) | TrLoss: {tr_loss:.4f} | ValLoss: {val_loss:.4f} | ValAcc: {val_acc*100:.2f}% | ValAUROC: {val_auroc:.4f} | ValPRAUC: {val_prauc:.4f} | Sens@90: {val_sens90:.4f}")

        history['epoch'].append(epoch + 1)
        history['train_loss'].append(tr_loss)
        history['val_loss'].append(val_loss)
        history['val_auroc'].append(val_auroc)
        history['val_prauc'].append(val_prauc)
        history['val_acc'].append(val_acc)
        history['sens_90'].append(val_sens90)

        if val_auroc > best_val_auroc:
            best_val_auroc = val_auroc
            best_epoch = epoch + 1
            best_metrics = {
                'best_epoch': best_epoch,
                'val_auroc': round(val_auroc, 4),
                'val_prauc': round(val_prauc, 4),
                'val_acc': round(val_acc, 4),
                'val_sens90': round(val_sens90, 4),
                'val_brier': round(val_brier, 4),
                'val_loss': round(val_loss, 4)
            }
            # Save checkpoint
            torch.save({
                'experiment': exp_name,
                'epoch': best_epoch,
                'model_state_dict': model.state_dict(),
                'val_auroc': val_auroc,
                'val_prauc': val_prauc,
                'val_acc': val_acc,
                'val_sens90': val_sens90,
                'config': exp_cfg,
                'history': history
            }, best_weights_path)
            print(f"    --> Saved new best checkpoint for {exp_name} (AUROC: {val_auroc:.4f})")

    return best_metrics, history


def main():
    print("="*80)
    print("MAMMOSCAN AI - TASK 3: CONTROLLED MODEL TRAINING IMPROVEMENTS")
    print("="*80)

    torch.set_num_threads(16)
    device = torch.device('cpu')

    train_df = pd.read_csv("outputs/splits/train.csv")
    val_df = pd.read_csv("outputs/splits/val.csv")

    experiments = {
        # Baseline ConvNeXt-Tiny from Stage 3:
        # AUROC: 0.6626, PR-AUC: 0.5903, Acc: 0.6078, Sens@90: 0.1762
        'exp1_class_weighted_bce': {
            'loss_type': 'weighted_bce',
            'sampler': 'standard_shuffle',
            'batch_size': 32,
            'max_epochs': 5,
            'samples_per_epoch': 2175,
            'backbone_lr': 1e-4,
            'head_lr': 1e-3,
            'weight_decay': 0.05,
            'use_affine': False
        },
        'exp2_focal_loss': {
            'loss_type': 'focal',
            'sampler': 'weighted',
            'batch_size': 32,
            'max_epochs': 5,
            'samples_per_epoch': 480,
            'backbone_lr': 1e-4,
            'head_lr': 1e-3,
            'weight_decay': 0.05,
            'use_affine': False
        },
        'exp3_optimized_convnext': {
            'loss_type': 'bce',
            'sampler': 'weighted',
            'batch_size': 32,
            'max_epochs': 7,
            'samples_per_epoch': 480,
            'backbone_lr': 1.5e-4,
            'head_lr': 2e-3,
            'weight_decay': 0.01,
            'use_affine': True
        }
    }

    all_results = []
    # Include verified baseline
    all_results.append({
        'Experiment': 'baseline_convnext',
        'Description': 'Stage 3 Baseline (LR 1e-4, wd 0.05, WeightedSampler, BCE)',
        'Best_Epoch': 4,
        'Val_AUROC': 0.6626,
        'Val_PRAUC': 0.5903,
        'Val_Accuracy': 0.6078,
        'Sens_at_90Spec': 0.1762,
        'Val_Brier': 0.2371,
        'Val_Loss': 0.6672
    })

    for exp_name, exp_cfg in experiments.items():
        metrics, hist = run_experiment(exp_name, exp_cfg, train_df, val_df, device)
        all_results.append({
            'Experiment': exp_name,
            'Description': (
                'Class-Weighted BCE with Shuffled Sampling' if 'weighted_bce' in exp_name
                else ('Focal Loss (gamma=2.0, alpha=0.55)' if 'focal' in exp_name
                else 'Optimized (LR 1.5e-4, wd 0.01, 7 ep, Affine Aug)')
            ),
            'Best_Epoch': metrics['best_epoch'],
            'Val_AUROC': metrics['val_auroc'],
            'Val_PRAUC': metrics['val_prauc'],
            'Val_Accuracy': metrics['val_acc'],
            'Sens_at_90Spec': metrics['val_sens90'],
            'Val_Brier': metrics['val_brier'],
            'Val_Loss': metrics['val_loss']
        })

    comp_df = pd.DataFrame(all_results)
    comp_df = comp_df.sort_values(by=['Val_AUROC', 'Val_PRAUC'], ascending=[False, False]).reset_index(drop=True)

    csv_path = "outputs/experiments/training_improvements_results.csv"
    comp_df.to_csv(csv_path, index=False)
    print(f"\nSaved improvement results to {csv_path}")

    with open("outputs/experiments/training_improvements_config.json", "w") as f:
        json.dump(experiments, f, indent=4)

    # Plot Comparison
    fig, ax = plt.subplots(figsize=(11, 6))
    x = np.arange(len(comp_df))
    w = 0.2

    ax.bar(x - 1.5*w, comp_df['Val_AUROC'], w, label='Val AUROC', color='#2b5c8f', edgecolor='black')
    ax.bar(x - 0.5*w, comp_df['Val_PRAUC'], w, label='Val PR-AUC', color='#4682b4', edgecolor='black')
    ax.bar(x + 0.5*w, comp_df['Val_Accuracy'], w, label='Val Accuracy', color='#5cb85c', edgecolor='black')
    ax.bar(x + 1.5*w, comp_df['Sens_at_90Spec'], w, label='Sens @ 90% Spec', color='#f0ad4e', edgecolor='black')

    ax.set_ylabel('Score', fontsize=11, fontweight='bold')
    ax.set_title('MammoScan AI: Controlled Training Improvement Comparison (Validation Cohort)', fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['Experiment']}\n{r['Description'][:25]}..." for _, r in comp_df.iterrows()], fontsize=8, fontweight='bold')
    ax.set_ylim(0.0, 0.85)
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(axis='y', linestyle='--', alpha=0.5)

    plot_path = "outputs/plots/training_improvements_comparison.png"
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"Saved comparison plot to {plot_path}")

    print("\n" + "="*80)
    print("TRAINING IMPROVEMENTS SUMMARY TABLE:")
    print("="*80)
    print(comp_df.to_string(index=False))

    winner = comp_df.iloc[0]
    print(f"\n[TOP-PERFORMING CONFIGURATION]: {winner['Experiment']} with Val AUROC: {winner['Val_AUROC']:.4f}")

if __name__ == "__main__":
    main()
