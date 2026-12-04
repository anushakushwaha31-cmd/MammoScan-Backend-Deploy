"""
MammoScan AI - Task 4: Validation-Based Model Selection & Threshold Optimization
Analyzes validation cohort predictions for the best performing model (ConvNeXt-Tiny with Class-Weighted BCE),
extracts Youden's J threshold, F1-optimal threshold, and high-sensitivity threshold.
Freezes the selected model checkpoint and saves outputs/experiments/selected_model_config.json.
"""

import os
import sys
import json
import shutil
import pandas as pd
import numpy as np
import cv2
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import timm
from sklearn.metrics import (
    roc_auc_score, average_precision_score, accuracy_score,
    balanced_accuracy_score, precision_score, recall_score, f1_score,
    roc_curve, precision_recall_curve, brier_score_loss, confusion_matrix
)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

class ValDataset(Dataset):
    def __init__(self, df):
        self.df = df.reset_index(drop=True)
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
        # ch0=Norm, ch1=CLAHE, ch2=HighPass
        stacked = np.stack([img[:, :, 0], img[:, :, 1], img[:, :, 2]], axis=-1)
        float_img = (stacked.astype(np.float32) / 255.0 - self.mean) / self.std
        tensor = torch.from_numpy(float_img.transpose(2, 0, 1)).float()
        return tensor, torch.tensor(target, dtype=torch.float32)


def main():
    print("="*80)
    print("MAMMOSCAN AI - TASK 4: VALIDATION-BASED MODEL SELECTION & OPERATING THRESHOLD")
    print("="*80)

    device = torch.device('cpu')
    torch.set_num_threads(16)

    # 1. Identify best checkpoint from training improvements
    ckpt_path = "outputs/experiments/exp1_class_weighted_bce_best.pt"
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint {ckpt_path} not found!")

    ckpt = torch.load(ckpt_path, map_location='cpu')
    print(f"Loaded checkpoint {ckpt_path}: Epoch {ckpt['epoch']}, Saved Val AUROC: {ckpt['val_auroc']:.4f}")

    model = timm.create_model('convnext_tiny', pretrained=False, num_classes=1).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    # 2. Evaluate on Validation Cohort (464 images)
    val_df = pd.read_csv("outputs/splits/val.csv")
    val_ds = ValDataset(val_df)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)

    val_logits = []
    val_targets = []

    criterion = nn.BCEWithLogitsLoss()
    total_val_loss = 0.0

    with torch.no_grad():
        for images, targets in val_loader:
            images = images.to(device)
            targets = targets.to(device)
            logits = model(images).squeeze(-1)
            loss = criterion(logits, targets)
            total_val_loss += loss.item() * len(targets)
            val_logits.extend(logits.cpu().numpy())
            val_targets.extend(targets.cpu().numpy())

    val_loss = total_val_loss / len(val_targets)
    val_probs = 1.0 / (1.0 + np.exp(-np.array(val_logits)))
    val_targets = np.array(val_targets)

    # 3. Validation Metrics
    val_auroc = roc_auc_score(val_targets, val_probs)
    val_prauc = average_precision_score(val_targets, val_probs)
    val_brier = brier_score_loss(val_targets, val_probs)

    print(f"\n--- Validation Performance Metrics ---")
    print(f"Validation Loss:      {val_loss:.4f}")
    print(f"Validation AUROC:     {val_auroc:.4f}")
    print(f"Validation PR-AUC:    {val_prauc:.4f}")
    print(f"Validation Brier:     {val_brier:.4f}")

    # 4. Operating Threshold Optimization on Validation Set
    fpr, tpr, roc_thresholds = roc_curve(val_targets, val_probs)
    # Youden's J = TPR - FPR = Sensitivity + Specificity - 1
    j_scores = tpr - fpr
    best_j_idx = np.argmax(j_scores)
    youden_thresh = float(roc_thresholds[best_j_idx])

    # F1-optimal threshold
    p_prec, p_rec, pr_thresholds = precision_recall_curve(val_targets, val_probs)
    f1_scores = 2 * (p_prec * p_rec) / np.maximum(p_prec + p_rec, 1e-8)
    best_f1_idx = np.argmax(f1_scores)
    f1_thresh = float(pr_thresholds[min(best_f1_idx, len(pr_thresholds)-1)])

    # High-Sensitivity threshold (target Sensitivity >= 80%)
    high_sens_indices = np.where(tpr >= 0.80)[0]
    high_sens_idx = high_sens_indices[0] if len(high_sens_indices) > 0 else 0
    high_sens_thresh = float(roc_thresholds[high_sens_idx])

    # 90% Specificity threshold (FPR <= 0.10)
    spec90_indices = np.where(fpr <= 0.10)[0]
    spec90_idx = spec90_indices[-1] if len(spec90_indices) > 0 else 0
    spec90_thresh = float(roc_thresholds[spec90_idx])
    sens_at_spec90 = float(tpr[spec90_idx])

    def evaluate_at_threshold(thresh):
        preds = (val_probs >= thresh).astype(int)
        cm = confusion_matrix(val_targets, preds)
        tn, fp, fn, tp = cm.ravel()
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        acc = accuracy_score(val_targets, preds)
        b_acc = balanced_accuracy_score(val_targets, preds)
        f1 = f1_score(val_targets, preds)
        return {
            'threshold': round(thresh, 4),
            'accuracy': round(acc, 4),
            'balanced_accuracy': round(b_acc, 4),
            'sensitivity': round(sens, 4),
            'specificity': round(spec, 4),
            'precision': round(prec, 4),
            'f1_score': round(f1, 4),
            'confusion_matrix': {'TN': int(tn), 'FP': int(fp), 'FN': int(fn), 'TP': int(tp)}
        }

    metrics_default = evaluate_at_threshold(0.50)
    metrics_youden = evaluate_at_threshold(youden_thresh)
    metrics_f1 = evaluate_at_threshold(f1_thresh)
    metrics_high_sens = evaluate_at_threshold(high_sens_thresh)
    metrics_spec90 = evaluate_at_threshold(spec90_thresh)

    print("\nOperating Threshold Comparison (Validation Cohort):")
    print(f"1. Default (0.50):       Sens={metrics_default['sensitivity']:.4f}, Spec={metrics_default['specificity']:.4f}, Prec={metrics_default['precision']:.4f}, F1={metrics_default['f1_score']:.4f}, BalAcc={metrics_default['balanced_accuracy']:.4f}")
    print(f"2. Youden's J ({youden_thresh:.4f}): Sens={metrics_youden['sensitivity']:.4f}, Spec={metrics_youden['specificity']:.4f}, Prec={metrics_youden['precision']:.4f}, F1={metrics_youden['f1_score']:.4f}, BalAcc={metrics_youden['balanced_accuracy']:.4f}")
    print(f"3. F1-Optimal ({f1_thresh:.4f}): Sens={metrics_f1['sensitivity']:.4f}, Spec={metrics_f1['specificity']:.4f}, Prec={metrics_f1['precision']:.4f}, F1={metrics_f1['f1_score']:.4f}, BalAcc={metrics_f1['balanced_accuracy']:.4f}")
    print(f"4. High-Sens ({high_sens_thresh:.4f}):  Sens={metrics_high_sens['sensitivity']:.4f}, Spec={metrics_high_sens['specificity']:.4f}, Prec={metrics_high_sens['precision']:.4f}, F1={metrics_high_sens['f1_score']:.4f}, BalAcc={metrics_high_sens['balanced_accuracy']:.4f}")
    print(f"5. 90% Spec ({spec90_thresh:.4f}):    Sens={metrics_spec90['sensitivity']:.4f}, Spec={metrics_spec90['specificity']:.4f}, Prec={metrics_spec90['precision']:.4f}, F1={metrics_spec90['f1_score']:.4f}, BalAcc={metrics_spec90['balanced_accuracy']:.4f}")

    # We select Youden's J as the primary balanced threshold for clinical triage
    selected_threshold = youden_thresh
    selected_operating_policy = {
        'primary_threshold': round(selected_threshold, 4),
        'rationale': "Youden's J statistic maximizes the sum of sensitivity and specificity (informedness), yielding optimal balanced accuracy across the screening cohort.",
        'screening_high_sensitivity_threshold': round(high_sens_thresh, 4),
        'high_specificity_threshold': round(spec90_thresh, 4)
    }

    # 5. Freeze Selected Model Checkpoint and Configuration
    frozen_ckpt_path = "outputs/checkpoints/mammoscan_selected_best.pt"
    shutil.copy2(ckpt_path, frozen_ckpt_path)
    print(f"\nFrozen official pipeline model saved to: {frozen_ckpt_path}")

    selected_config = {
        'model_name': 'ConvNeXt-Tiny',
        'timm_backbone': 'convnext_tiny',
        'checkpoint_path': frozen_ckpt_path,
        'source_experiment': 'exp1_class_weighted_bce',
        'best_epoch': int(ckpt['epoch']),
        'loss_function': 'BCEWithLogitsLoss(pos_weight=1.270)',
        'sampling_strategy': 'Standard Shuffled Sampling (2,175 samples/epoch)',
        'optimizer': 'AdamW',
        'backbone_lr': 1e-4,
        'head_lr': 1e-3,
        'weight_decay': 0.05,
        'preprocessing_specification': {
            'resolution': [224, 224],
            'channels': 3,
            'channel_1': 'Normalized Grayscale (1st-99th percentile)',
            'channel_2': 'CLAHE (clipLimit=2.0, tileGridSize=8x8)',
            'channel_3': 'High-Pass Filtered (Gaussian subtraction, sigma=3.0)',
            'laterality': 'Standardized left-facing chest wall'
        },
        'validation_metrics': {
            'loss': round(val_loss, 4),
            'auroc': round(val_auroc, 4),
            'pr_auc': round(val_prauc, 4),
            'brier_score': round(val_brier, 4),
            'sens_at_90_spec': round(sens_at_spec90, 4)
        },
        'threshold_policies': {
            'selected_youden_threshold': metrics_youden,
            'default_0_50': metrics_default,
            'f1_optimal_threshold': metrics_f1,
            'screening_high_sensitivity': metrics_high_sens,
            'high_specificity_90': metrics_spec90
        }
    }

    cfg_out = "outputs/experiments/selected_model_config.json"
    with open(cfg_out, 'w') as f:
        json.dump(selected_config, f, indent=4)
    print(f"Saved selected model configuration to {cfg_out}")

    # 6. Plot Validation ROC & Operating Threshold Curves
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # ROC Curve
    axes[0].plot(fpr, tpr, color='#2b5c8f', lw=2.5, label=f'ConvNeXt-Tiny (AUROC = {val_auroc:.4f})')
    axes[0].plot([0, 1], [0, 1], color='gray', linestyle='--', label='Random Chance')
    axes[0].scatter(fpr[best_j_idx], tpr[best_j_idx], color='red', s=100, zorder=5, 
                   label=f"Youden's J ({youden_thresh:.2f}): Sens={metrics_youden['sensitivity']:.2f}, Spec={metrics_youden['specificity']:.2f}")
    axes[0].scatter(fpr[spec90_idx], tpr[spec90_idx], color='green', s=100, zorder=5, 
                   label=f"90% Spec ({spec90_thresh:.2f}): Sens={sens_at_spec90:.2f}")
    axes[0].set_xlabel('False Positive Rate (1 - Specificity)', fontsize=11, fontweight='bold')
    axes[0].set_ylabel('True Positive Rate (Sensitivity)', fontsize=11, fontweight='bold')
    axes[0].set_title('Validation ROC Curve & Operating Thresholds', fontsize=12, fontweight='bold')
    axes[0].legend(loc='lower right', fontsize=9)
    axes[0].grid(True, linestyle='--', alpha=0.5)

    # Precision-Recall Curve
    axes[1].plot(p_rec, p_prec, color='#d9534f', lw=2.5, label=f'PR Curve (PR-AUC = {val_prauc:.4f})')
    baseline_prev = val_targets.mean()
    axes[1].axhline(baseline_prev, color='gray', linestyle='--', label=f'Baseline Prevalence ({baseline_prev:.2f})')
    axes[1].scatter(p_rec[best_f1_idx], p_prec[best_f1_idx], color='purple', s=100, zorder=5,
                   label=f"F1-Optimal ({f1_thresh:.2f}): F1={metrics_f1['f1_score']:.2f}, Prec={metrics_f1['precision']:.2f}")
    axes[1].set_xlabel('Recall (Sensitivity)', fontsize=11, fontweight='bold')
    axes[1].set_ylabel('Precision (Positive Predictive Value)', fontsize=11, fontweight='bold')
    axes[1].set_title('Validation Precision-Recall Curve', fontsize=12, fontweight='bold')
    axes[1].legend(loc='upper right', fontsize=9)
    axes[1].grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    plot_path = "outputs/plots/validation_operating_thresholds.png"
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"Saved threshold plot to {plot_path}")

    # Save validation logits/targets cache for calibration
    np.savez("outputs/experiments/val_logits_targets.npz", logits=val_logits, probs=val_probs, targets=val_targets)
    print("Saved validation predictions to outputs/experiments/val_logits_targets.npz for calibration.")

if __name__ == "__main__":
    main()
