"""
MammoScan AI - Step 3: Multi-Architecture Model Training and Validation Selection
Senior PyTorch and Medical Imaging ML Engineer
"""

import os
import sys
import time
import math
import random
import json
import logging
import pandas as pd
import numpy as np
import cv2
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
import timm
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, roc_curve
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

class MammoDataset(Dataset):
    def __init__(self, df, is_train=True):
        self.df = df.reset_index(drop=True)
        self.is_train = is_train
        self.paths = self.df['preprocessed_path'].tolist()
        self.targets = self.df['binary_target'].tolist()
        
        # Mean & Std for ImageNet normalization
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        target = float(self.targets[idx])
        
        # Preprocessed image is cached as (224, 224, 3) uint8 BGR
        img = cv2.imread(path)
        if img is None:
            raise FileNotFoundError(f"Failed to read cached image: {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        # Augmentation during training
        if self.is_train:
            # Random horizontal flip
            if random.random() > 0.5:
                img = np.fliplr(img).copy()
            # Random slight brightness / contrast perturbation
            if random.random() > 0.5:
                alpha = random.uniform(0.9, 1.1)
                beta = random.uniform(-0.05, 0.05)
                img = np.clip(alpha * img + beta, 0.0, 1.0)

        # Normalize
        img = (img - self.mean) / self.std
        # Transpose to (C, H, W)
        tensor_img = torch.from_numpy(img.transpose(2, 0, 1)).float()
        return tensor_img, torch.tensor(target, dtype=torch.float32)


def get_dataloaders(train_csv, val_csv, batch_size=32, num_samples_per_epoch=480):
    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)

    # Class balancing with WeightedRandomSampler
    targets = train_df['binary_target'].values
    class_counts = np.bincount(targets)
    class_weights = 1.0 / np.maximum(class_counts, 1)
    sample_weights = class_weights[targets]
    sampler = WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=num_samples_per_epoch,
        replacement=True
    )

    train_ds = MammoDataset(train_df, is_train=True)
    val_ds = MammoDataset(val_df, is_train=False)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, sampler=sampler,
        num_workers=0, pin_memory=torch.cuda.is_available()
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=0, pin_memory=torch.cuda.is_available()
    )

    return train_loader, val_loader, train_df, val_df


def create_model_and_optimizer(model_name, timm_name, device):
    print(f"Instantiating {model_name} ({timm_name}) with ImageNet-pretrained weights...")
    model = timm.create_model(timm_name, pretrained=True, num_classes=1)
    model = model.to(device)

    # Separate backbone and head parameters
    classifier = model.get_classifier()
    head_ids = set(id(p) for p in classifier.parameters())
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids and p.requires_grad]
    head_params = [p for p in model.parameters() if id(p) in head_ids and p.requires_grad]

    optimizer = torch.optim.AdamW([
        {'params': backbone_params, 'lr': 1e-4, 'weight_decay': 0.05},
        {'params': head_params, 'lr': 1e-3, 'weight_decay': 0.05}
    ])

    return model, optimizer


def compute_metrics(y_true, y_prob):
    y_true = np.array(y_true)
    y_prob = np.array(y_prob)
    y_pred = (y_prob >= 0.5).astype(int)

    acc = accuracy_score(y_true, y_pred)
    try:
        auroc = roc_auc_score(y_true, y_prob)
    except Exception:
        auroc = 0.5
    try:
        pr_auc = average_precision_score(y_true, y_prob)
    except Exception:
        pr_auc = float(np.mean(y_true))

    # Sensitivity at 90% specificity
    try:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        # Specificity = 1 - FPR >= 0.90 => FPR <= 0.10
        idx = np.where(fpr <= 0.10)[0]
        sens_at_90_spec = float(tpr[idx[-1]]) if len(idx) > 0 else 0.0
    except Exception:
        sens_at_90_spec = 0.0

    return acc, auroc, pr_auc, sens_at_90_spec


def train_single_model(model_key, timm_name, config, device, train_loader, val_loader):
    print("\n" + "="*75)
    print(f"TRAINING MODEL: {model_key} ({timm_name})")
    print("="*75)

    log_file = f"outputs/training_logs/{model_key}_train.log"
    checkpoint_path = f"outputs/checkpoints/{model_key}_best.pt"
    
    # Check if a valid checkpoint already exists to resume from
    best_val_auroc = -1.0
    best_val_prauc = -1.0
    best_val_sens90 = -1.0
    best_val_acc = -1.0
    best_epoch = -1
    start_epoch = 0
    history = {
        'epoch': [], 'train_loss': [], 'val_loss': [],
        'train_acc': [], 'val_acc': [], 'train_auroc': [],
        'val_auroc': [], 'val_prauc': [], 'val_sens90': []
    }

    if os.path.exists(checkpoint_path):
        try:
            ckpt = torch.load(checkpoint_path, map_location='cpu')
            if 'epoch' in ckpt and 'metrics_history' in ckpt:
                print(f"Found existing valid checkpoint for {model_key} at epoch {ckpt['epoch']} (Val AUROC: {ckpt['val_auroc']:.4f})")
                history = ckpt['metrics_history']
                best_val_auroc = ckpt['val_auroc']
                best_val_prauc = ckpt['val_prauc']
                best_val_acc = ckpt['val_acc']
                best_val_sens90 = ckpt.get('val_sens90', 0.0)
                best_epoch = ckpt['epoch']
                start_epoch = len(history['epoch'])
                if start_epoch >= config['max_epochs']:
                    print(f"Model {model_key} already fully trained for {start_epoch} epochs. Skipping to next.")
                    return history, {
                        'model_key': model_key,
                        'timm_name': timm_name,
                        'best_epoch': best_epoch,
                        'best_val_auroc': best_val_auroc,
                        'best_val_prauc': best_val_prauc,
                        'best_val_acc': best_val_acc,
                        'best_val_sens90': best_val_sens90
                    }
        except Exception as e:
            print(f"Could not resume checkpoint ({e}). Starting fresh.")

    model, optimizer = create_model_and_optimizer(model_key, timm_name, device)
    criterion = nn.BCEWithLogitsLoss()

    # Scheduler with warmup
    warmup_epochs = 1
    total_epochs = config['max_epochs']
    warmup_sched = LinearLR(optimizer, start_factor=0.1, total_iters=warmup_epochs)
    cosine_sched = CosineAnnealingLR(optimizer, T_max=max(1, total_epochs - warmup_epochs), eta_min=1e-6)
    scheduler = SequentialLR(optimizer, schedulers=[warmup_sched, cosine_sched], milestones=[warmup_epochs])

    # Fast forward scheduler if resuming
    for _ in range(start_epoch):
        scheduler.step()

    patience = config['patience']
    epochs_no_improve = 0

    with open(log_file, "a") as f_log:
        f_log.write(f"--- Training Start for {model_key} ({timm_name}) ---\n")
        f_log.write(f"Device: {device}, Max Epochs: {total_epochs}, Patience: {patience}\n")
        f_log.write("Epoch,TrainLoss,ValLoss,TrainAcc,ValAcc,TrainAUROC,ValAUROC,ValPRAUC,ValSens90\n")

    for epoch in range(start_epoch, total_epochs):
        t_epoch_start = time.time()
        
        # 1. Training Phase
        model.train()
        train_loss_total = 0.0
        train_preds, train_targets = [], []

        for step, (images, targets) in enumerate(train_loader):
            images = images.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            outputs = model(images).squeeze(-1)
            loss = criterion(outputs, targets)
            loss.backward()

            # Gradient clipping: 1.0
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss_total += loss.item() * len(targets)
            probs = torch.sigmoid(outputs).detach().cpu().numpy()
            train_preds.extend(probs)
            train_targets.extend(targets.cpu().numpy())

        scheduler.step()
        train_loss = train_loss_total / len(train_targets)
        train_acc, train_auroc, _, _ = compute_metrics(train_targets, train_preds)

        # 2. Validation Phase (Full 464 images)
        model.eval()
        val_loss_total = 0.0
        val_preds, val_targets = [], []

        with torch.no_grad():
            for images, targets in val_loader:
                images = images.to(device)
                targets = targets.to(device)
                outputs = model(images).squeeze(-1)
                loss = criterion(outputs, targets)

                val_loss_total += loss.item() * len(targets)
                probs = torch.sigmoid(outputs).cpu().numpy()
                val_preds.extend(probs)
                val_targets.extend(targets.cpu().numpy())

        val_loss = val_loss_total / len(val_targets)
        val_acc, val_auroc, val_prauc, val_sens90 = compute_metrics(val_targets, val_preds)

        t_epoch = time.time() - t_epoch_start

        # Record metrics
        history['epoch'].append(epoch + 1)
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['train_auroc'].append(train_auroc)
        history['val_auroc'].append(val_auroc)
        history['val_prauc'].append(val_prauc)
        history['val_sens90'].append(val_sens90)

        log_line = (f"Epoch {epoch+1:02d}/{total_epochs:02d} [{t_epoch:.1f}s] | "
                    f"TrLoss: {train_loss:.4f} | ValLoss: {val_loss:.4f} | "
                    f"TrAcc: {train_acc*100:.2f}% | ValAcc: {val_acc*100:.2f}% | "
                    f"TrAUROC: {train_auroc:.4f} | ValAUROC: {val_auroc:.4f} | "
                    f"ValPRAUC: {val_prauc:.4f} | ValSens@90Spec: {val_sens90:.4f}")
        print(log_line)

        with open(log_file, "a") as f_log:
            f_log.write(f"{epoch+1},{train_loss:.4f},{val_loss:.4f},{train_acc:.4f},{val_acc:.4f},"
                        f"{train_auroc:.4f},{val_auroc:.4f},{val_prauc:.4f},{val_sens90:.4f}\n")

        # Early stopping & best checkpoint check based on Validation AUROC (tie breaker: Val PR-AUC)
        is_best = False
        if val_auroc > best_val_auroc + 1e-4:
            is_best = True
        elif abs(val_auroc - best_val_auroc) <= 1e-4 and val_prauc > best_val_prauc:
            is_best = True

        if is_best:
            best_val_auroc = val_auroc
            best_val_prauc = val_prauc
            best_val_acc = val_acc
            best_val_sens90 = val_sens90
            best_epoch = epoch + 1
            epochs_no_improve = 0

            # Save best checkpoint
            torch.save({
                'model_key': model_key,
                'timm_name': timm_name,
                'epoch': best_epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_auroc': best_val_auroc,
                'val_prauc': best_val_prauc,
                'val_acc': best_val_acc,
                'val_sens90': best_val_sens90,
                'metrics_history': history
            }, checkpoint_path)
            print(f"  --> Saved new best checkpoint for {model_key} (AUROC: {best_val_auroc:.4f}, PR-AUC: {best_val_prauc:.4f})")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping triggered for {model_key} after {patience} epochs without improvement.")
                break

    best_summary = {
        'model_key': model_key,
        'timm_name': timm_name,
        'best_epoch': best_epoch,
        'best_val_auroc': best_val_auroc,
        'best_val_prauc': best_val_prauc,
        'best_val_acc': best_val_acc,
        'best_val_sens90': best_val_sens90
    }
    return history, best_summary


def plot_all_results(all_histories, comparison_df):
    os.makedirs("outputs/plots", exist_ok=True)

    # 1. Model Comparison Plot
    fig, ax = plt.subplots(figsize=(12, 7))
    models = comparison_df['Model'].tolist()
    x = np.arange(len(models))
    width = 0.2

    r1 = ax.bar(x - 1.5*width, comparison_df['Val_AUROC'], width, label='Val AUROC', color='#2b5c8f', edgecolor='black')
    r2 = ax.bar(x - 0.5*width, comparison_df['Val_PRAUC'], width, label='Val PR-AUC', color='#4682b4', edgecolor='black')
    r3 = ax.bar(x + 0.5*width, comparison_df['Val_Accuracy'], width, label='Val Accuracy', color='#5cb85c', edgecolor='black')
    r4 = ax.bar(x + 1.5*width, comparison_df['Val_Sens_at_90Spec'], width, label='Sens @ 90% Spec', color='#f0ad4e', edgecolor='black')

    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_title('MammoScan AI: Candidate Model Architecture Comparison (Validation Cohort)', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=11, fontweight='bold')
    ax.set_ylim(0.0, 1.05)
    ax.legend(loc='lower right', fontsize=11)
    ax.grid(axis='y', linestyle='--', alpha=0.5)

    # Label values
    for r in [r1, r2, r3, r4]:
        for bar in r:
            val = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., val + 0.015, f"{val:.3f}", ha='center', va='bottom', fontsize=8, rotation=90)

    # Highlight winner
    best_idx = comparison_df['Val_AUROC'].argmax()
    best_model_name = models[best_idx]
    ax.annotate(f"Selected Candidate: {best_model_name}\n(Highest Val AUROC)",
                xy=(best_idx, comparison_df['Val_AUROC'].iloc[best_idx]),
                xytext=(best_idx, 0.95),
                arrowprops=dict(facecolor='red', shrink=0.08, width=2, headwidth=8),
                ha='center', fontsize=11, fontweight='bold', bbox=dict(boxstyle="round,pad=0.4", fc="yellow", alpha=0.8))

    plt.tight_layout()
    comp_plot_path = "outputs/plots/model_comparison.png"
    plt.savefig(comp_plot_path, dpi=300)
    plt.close()
    print(f"Saved model comparison plot to {comp_plot_path}")

    # 2. Training Curves Across All Models
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('MammoScan AI: Training & Validation Dynamics Across Candidate Architectures', fontsize=15, fontweight='bold', y=0.98)

    colors = {'swin_tiny': '#e41a1c', 'convnext_tiny': '#377eb8', 'efficientnetv2_s': '#4daf4a', 'resnet50': '#984ea3'}
    markers = {'swin_tiny': 'o', 'convnext_tiny': 's', 'efficientnetv2_s': '^', 'resnet50': 'd'}

    for key, hist in all_histories.items():
        eps = hist['epoch']
        c = colors.get(key, '#333333')
        m = markers.get(key, 'o')
        label = key

        # Loss (Train & Val)
        axes[0, 0].plot(eps, hist['val_loss'], label=f"{label} (Val)", color=c, marker=m, linewidth=2)
        axes[0, 0].plot(eps, hist['train_loss'], color=c, linestyle=':', alpha=0.6)

        # Accuracy
        axes[0, 1].plot(eps, [a*100 for a in hist['val_acc']], label=label, color=c, marker=m, linewidth=2)

        # AUROC
        axes[1, 0].plot(eps, hist['val_auroc'], label=label, color=c, marker=m, linewidth=2)

        # PR-AUC
        axes[1, 1].plot(eps, hist['val_prauc'], label=label, color=c, marker=m, linewidth=2)

    axes[0, 0].set_title('Cross-Entropy Loss (Solid: Val, Dotted: Train)', fontsize=11, fontweight='bold')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, linestyle='--', alpha=0.5)

    axes[0, 1].set_title('Validation Accuracy (%)', fontsize=11, fontweight='bold')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy (%)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, linestyle='--', alpha=0.5)

    axes[1, 0].set_title('Validation AUROC (Primary Metric)', fontsize=11, fontweight='bold')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('AUROC')
    axes[1, 0].legend()
    axes[1, 0].grid(True, linestyle='--', alpha=0.5)

    axes[1, 1].set_title('Validation PR-AUC (Tie-Breaker)', fontsize=11, fontweight='bold')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('PR-AUC')
    axes[1, 1].legend()
    axes[1, 1].grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    curves_plot_path = "outputs/plots/training_curves_all_models.png"
    plt.savefig(curves_plot_path, dpi=300)
    plt.close()
    print(f"Saved training curves plot to {curves_plot_path}")


def main():
    print("="*80)
    print("MAMMOSCAN AI - STEP 3: MODEL TRAINING & VALIDATION SELECTION")
    print("="*80)

    set_seed(42)
    torch.set_num_threads(16)

    # Detect Device & VRAM
    if torch.cuda.is_available():
        device = torch.device('cuda:0')
        gpu_name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"GPU Detected: {gpu_name} ({vram:.2f} GB VRAM)")
        batch_size = 32
        max_epochs = 20
        samples_per_epoch = 1000
    else:
        device = torch.device('cpu')
        print(f"No CUDA GPU detected. Falling back gracefully to CPU configuration (16 PyTorch threads).")
        batch_size = 32
        max_epochs = 5
        samples_per_epoch = 480

    config = {
        'batch_size': batch_size,
        'max_epochs': max_epochs,
        'patience': 7,
        'backbone_lr': 1e-4,
        'head_lr': 1e-3,
        'weight_decay': 0.05,
        'samples_per_epoch': samples_per_epoch
    }

    # Load Splits
    train_csv = "outputs/splits/train.csv"
    val_csv = "outputs/splits/val.csv"
    train_loader, val_loader, train_df, val_df = get_dataloaders(
        train_csv, val_csv, batch_size=config['batch_size'], num_samples_per_epoch=config['samples_per_epoch']
    )
    print(f"Loaded manifests: Train={len(train_df)} images ({len(train_loader)} batches/epoch), Val={len(val_df)} images ({len(val_loader)} batches)")

    # 4 Candidate Architectures
    candidate_models = [
        ('swin_tiny', 'swin_tiny_patch4_window7_224'),
        ('convnext_tiny', 'convnext_tiny'),
        ('efficientnetv2_s', 'tf_efficientnetv2_s.in1k'),
        ('resnet50', 'resnet50')
    ]

    all_histories = {}
    best_summaries = []

    for model_key, timm_name in candidate_models:
        try:
            history, best_summary = train_single_model(
                model_key, timm_name, config, device, train_loader, val_loader
            )
            all_histories[model_key] = history
            best_summaries.append(best_summary)
        except Exception as e:
            print(f"ERROR training {model_key}: {e}")
            logging.exception(f"Failed model {model_key}")
            # Do not silently skip: report error
            raise e

    # Build Comparison DataFrame
    comp_records = []
    for s in best_summaries:
        comp_records.append({
            'Model': s['model_key'],
            'Architecture': s['timm_name'],
            'Best_Epoch': s['best_epoch'],
            'Val_AUROC': round(s['best_val_auroc'], 4),
            'Val_PRAUC': round(s['best_val_prauc'], 4),
            'Val_Accuracy': round(s['best_val_acc'], 4),
            'Val_Sens_at_90Spec': round(s['best_val_sens90'], 4)
        })
    comp_df = pd.DataFrame(comp_records)

    # Sort according to selection criteria:
    # 1. Val AUROC desc, 2. Val PR-AUC desc, 3. Sens @ 90% Spec desc
    comp_df = comp_df.sort_values(
        by=['Val_AUROC', 'Val_PRAUC', 'Val_Sens_at_90Spec'],
        ascending=[False, False, False]
    ).reset_index(drop=True)

    csv_path = "outputs/model_comparison.csv"
    comp_df.to_csv(csv_path, index=False)
    print(f"\nSaved model comparison CSV to {csv_path}")

    # Generate Plots
    plot_all_results(all_histories, comp_df)

    # Verify Checkpoints
    print("\n" + "="*75)
    print("VERIFYING MODEL CHECKPOINTS CAN BE LOADED:")
    print("="*75)
    for model_key, timm_name in candidate_models:
        ckpt_p = f"outputs/checkpoints/{model_key}_best.pt"
        assert os.path.exists(ckpt_p), f"Missing checkpoint: {ckpt_p}"
        ckpt = torch.load(ckpt_p, map_location='cpu')
        test_m = timm.create_model(timm_name, pretrained=False, num_classes=1)
        test_m.load_state_dict(ckpt['model_state_dict'])
        print(f"  [VERIFIED] {ckpt_p} loaded successfully! Epoch: {ckpt['epoch']}, Val AUROC: {ckpt['val_auroc']:.4f}")

    # Final Selected Candidate Announcement
    selected_winner = comp_df.iloc[0]
    print("\n" + "="*75)
    print("FINAL VALIDATION-SELECTED ARCHITECTURE:")
    print("="*75)
    print(f"Model:                {selected_winner['Model']} ({selected_winner['Architecture']})")
    print(f"Best Epoch:           {selected_winner['Best_Epoch']}")
    print(f"Validation AUROC:     {selected_winner['Val_AUROC']:.4f} (Primary selection metric)")
    print(f"Validation PR-AUC:    {selected_winner['Val_PRAUC']:.4f} (Secondary tie-breaker)")
    print(f"Validation Accuracy:  {selected_winner['Val_Accuracy']*100:.2f}%")
    print(f"Sens @ 90% Spec:      {selected_winner['Val_Sens_at_90Spec']:.4f}")
    print("\nNote: Test set evaluation was strictly withheld per instructions.")
    print("="*75)

if __name__ == "__main__":
    main()
