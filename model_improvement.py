"""
MammoScan AI — Model Improvement Experiments
=============================================
Autonomous ML engineering: experiments to improve AUROC beyond 0.6372 baseline.

Experiment plan (prioritized by expected impact):
  Exp-A: ConvNeXt-Tiny  | ROI crops 224x224   | cosine LR + augmentation
  Exp-B: EfficientNetV2-S| ROI crops 224x224   | cosine LR + augmentation
  Exp-C: ConvNeXt-Tiny  | ROI crops 384x384   | cosine LR + augmentation
  Exp-D: ConvNeXt-Tiny  | Full mammo 224x224  | cosine LR + frozen-then-unfreeze
  Exp-E: ConvNeXt-Tiny  | Full+ROI dual-input | late fusion

Key hypothesis: ROI crops should dramatically outperform full-mammogram
classification because the lesion is centred in the frame, reducing the
model's search space from 5000x7000 to a focused lesion window.

Run with:  python model_improvement.py
"""

import os, sys, json, csv, time, random, warnings
import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import timm
from sklearn.metrics import (
    roc_auc_score, average_precision_score, accuracy_score,
    balanced_accuracy_score, brier_score_loss,
    precision_score, recall_score, f1_score, confusion_matrix,
)

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
OUTPUTS_DIR     = os.path.join(BASE_DIR, "outputs")
CKPT_DIR        = os.path.join(OUTPUTS_DIR, "checkpoints")
PLOTS_DIR       = os.path.join(OUTPUTS_DIR, "plots")
REPORTS_DIR     = os.path.join(OUTPUTS_DIR, "reports")
IMPR_DIR        = os.path.join(OUTPUTS_DIR, "improvement")  # new dir
CROP_CACHE_DIR  = os.path.join(OUTPUTS_DIR, "preprocessed_crops")

for d in [CKPT_DIR, PLOTS_DIR, REPORTS_DIR, IMPR_DIR, CROP_CACHE_DIR]:
    os.makedirs(d, exist_ok=True)

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.set_num_threads(min(16, os.cpu_count() or 4))

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ─────────────────────────────────────────────────────────────────────────────
# Step 1 — Build ROI crop split manifests
# ─────────────────────────────────────────────────────────────────────────────

def build_roi_manifest():
    """
    Match each lesion's ROI crop JPEG to its patient_id and binary label,
    then assign to train/val/test using the EXISTING patient-level splits.
    Strategy: Extract patient_id+side+view+abn_id from PatientName field in
    dicom_info.csv, then join to metadata CSVs on those keys to get lesion-level labels.
    Returns DataFrames: (crop_train, crop_val, crop_test)
    """
    cache_path = os.path.join(IMPR_DIR, "roi_manifest.csv")
    if os.path.exists(cache_path):
        df = pd.read_csv(cache_path)
        return (df[df.split=="train"].reset_index(drop=True),
                df[df.split=="val"].reset_index(drop=True),
                df[df.split=="test"].reset_index(drop=True))

    import re as _re
    print("[ROI manifest] Building from metadata CSVs …")

    # Load dicom_info — contains all 10,237 JPEG entries
    dicom = pd.read_csv(os.path.join(BASE_DIR, "CBIS-DDSM-KAGGLE/csv/dicom_info.csv"))
    crops = dicom[dicom["SeriesDescription"].str.lower().str.contains("crop", na=False)].copy()
    # Fix JPEG path: dicom_info has 'CBIS-DDSM/' but files are in 'CBIS-DDSM-KAGGLE/'
    crops["local_jpeg"] = crops["image_path"].str.replace("CBIS-DDSM/", "CBIS-DDSM-KAGGLE/", regex=False)

    def parse_patient_name(name):
        """Extract patient_id, side, view, abn_id from PatientName field."""
        if pd.isna(name): return None, None, None, None
        name = str(name)
        m = _re.search(r'P_(\d{5})', name)
        pid  = f"P_{m.group(1)}" if m else None
        side = "LEFT"  if "LEFT"  in name.upper() else ("RIGHT" if "RIGHT" in name.upper() else None)
        view = "CC"    if "_CC"   in name         else ("MLO"   if "_MLO"  in name         else None)
        a    = _re.search(r'_(\d+)$', name.strip())
        abn  = int(a.group(1)) if a else 1
        return pid, side, view, abn

    parsed = crops["PatientName"].apply(lambda n: pd.Series(parse_patient_name(n),
                                        index=["patient_id","side","view","abn_id"]))
    crops = crops.join(parsed)
    crops = crops.dropna(subset=["patient_id"]).copy()

    # Load all 4 metadata CSVs; normalise column names
    meta_parts = []
    for fname in ["mass_case_description_train_set.csv",
                  "mass_case_description_test_set.csv",
                  "calc_case_description_train_set.csv",
                  "calc_case_description_test_set.csv"]:
        df = pd.read_csv(os.path.join(BASE_DIR, "CBIS-DDSM-KAGGLE/csv", fname))
        df.columns = [c.strip().lower() for c in df.columns]
        meta_parts.append(df)
    all_meta = pd.concat(meta_parts, ignore_index=True)
    all_meta["side"] = all_meta["left or right breast"].str.upper().str.strip()
    all_meta["view"] = all_meta["image view"].str.upper().str.strip()
    all_meta["binary_target"] = all_meta["pathology"].apply(
        lambda p: 1 if "MALIGNANT" in str(p).upper() else 0)
    all_meta["label"] = all_meta["pathology"].str.strip()
    all_meta.rename(columns={"abnormality id": "abn_id"}, inplace=True)

    # Join on patient_id + side + view + abn_id  (lesion-level label)
    merged = crops.merge(
        all_meta[["patient_id", "side", "view", "abn_id", "binary_target", "label"]],
        on=["patient_id", "side", "view", "abn_id"],
        how="inner",
    )
    # Verify JPEG files exist
    merged["local_jpeg"] = merged["local_jpeg"].str.strip()
    merged = merged[merged["local_jpeg"].apply(os.path.exists)].copy()
    print(f"  Found {len(merged):,} ROI crop JPEGs on disk with verified labels")

    # Assign train/val/test using EXISTING patient-level split patient IDs
    train_df  = pd.read_csv(os.path.join(BASE_DIR, "outputs/splits/train.csv"))
    val_df    = pd.read_csv(os.path.join(BASE_DIR, "outputs/splits/val.csv"))
    test_df   = pd.read_csv(os.path.join(BASE_DIR, "outputs/splits/test.csv"))
    train_pids = set(train_df["patient_id"].unique())
    val_pids   = set(val_df["patient_id"].unique())
    test_pids  = set(test_df["patient_id"].unique())

    def assign_split(pid):
        if pid in train_pids: return "train"
        if pid in val_pids:   return "val"
        if pid in test_pids:  return "test"
        return "unknown"

    merged["split"] = merged["patient_id"].apply(assign_split)
    merged = merged[merged["split"] != "unknown"].copy()
    merged = merged[["patient_id","local_jpeg","binary_target","label","side","view","abn_id","split"]
                    ].reset_index(drop=True)
    merged.to_csv(cache_path, index=False)
    print(f"  Saved ROI manifest → {cache_path}")
    for sp in ["train","val","test"]:
        n  = (merged.split == sp).sum()
        np = (merged[merged.split == sp]["binary_target"] == 1).sum()
        print(f"    {sp}: {n} crops  ({np} malignant / {n-np} benign)")

    return (merged[merged.split=="train"].reset_index(drop=True),
            merged[merged.split=="val"].reset_index(drop=True),
            merged[merged.split=="test"].reset_index(drop=True))


# ─────────────────────────────────────────────────────────────────────────────
# Step 2 — Preprocessing
# ─────────────────────────────────────────────────────────────────────────────

def preprocess_roi_crop(img_bgr: np.ndarray, size: int = 224) -> np.ndarray:
    """
    Preprocess a ROI crop for training.
    Returns (size, size, 3) float32 tensor-ready array (before ToTensor).
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    p1, p99 = np.percentile(gray, 1), np.percentile(gray, 99)
    if p99 > p1:
        gray = np.clip((gray - p1) / (p99 - p1) * 255.0, 0, 255).astype(np.uint8)
    else:
        gray = gray.astype(np.uint8)

    gray_r = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    ch2 = clahe.apply(gray_r)
    blur = cv2.GaussianBlur(gray_r, (0, 0), sigmaX=3.0)
    hp   = cv2.subtract(gray_r, blur)
    ch3  = cv2.normalize(hp, None, 0, 255, cv2.NORM_MINMAX)

    stacked = np.stack([gray_r, ch2, ch3], axis=-1)   # H×W×3 uint8
    return stacked


def preprocess_full_mammo(prep_path: str) -> np.ndarray:
    """Load an already-cached 224×224 preprocessed full mammogram (uint8 RGB)."""
    img = cv2.imread(prep_path)
    if img is None:
        raise ValueError(f"Cannot load: {prep_path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def to_tensor(img_uint8: np.ndarray) -> torch.Tensor:
    """uint8 H×W×3 → normalised float32 tensor C×H×W."""
    x = img_uint8.astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1)).float()


# ─────────────────────────────────────────────────────────────────────────────
# Step 3 — Datasets
# ─────────────────────────────────────────────────────────────────────────────

class ROICropDataset(Dataset):
    def __init__(self, df: pd.DataFrame, size: int = 224, augment: bool = False,
                 base_dir: str = BASE_DIR, cache_dir: str = CROP_CACHE_DIR):
        self.df       = df.reset_index(drop=True)
        self.size     = size
        self.augment  = augment
        self.base_dir = base_dir
        self.cache_dir = os.path.join(cache_dir, f"s{size}")
        os.makedirs(self.cache_dir, exist_ok=True)

    def __len__(self): return len(self.df)

    def _cache_key(self, idx):
        row = self.df.iloc[idx]
        base = os.path.basename(str(row["local_jpeg"])).replace(".jpg","")
        return os.path.join(self.cache_dir, f"{base}_{idx}.npy")

    def __getitem__(self, idx):
        row   = self.df.iloc[idx]
        label = int(row["binary_target"])

        cache = self._cache_key(idx)
        if os.path.exists(cache):
            img = np.load(cache)
        else:
            p = str(row["local_jpeg"])
            path = p if os.path.isabs(p) else os.path.join(self.base_dir, p)
            raw  = cv2.imread(path)
            if raw is None:
                img = np.zeros((self.size, self.size, 3), dtype=np.uint8)
            else:
                img = preprocess_roi_crop(raw, self.size)
            np.save(cache, img)

        if self.augment:
            img = self._augment(img)

        return to_tensor(img), torch.tensor(label, dtype=torch.float32)

    def _augment(self, img: np.ndarray) -> np.ndarray:
        """Medical-safe augmentation: minimal distortion."""
        # Random horizontal flip (safe — CBIS-DDSM uses left/right images)
        if random.random() < 0.5:
            img = np.fliplr(img).copy()
        # Mild rotation (±10°)
        if random.random() < 0.5:
            angle = random.uniform(-10, 10)
            h, w  = img.shape[:2]
            M     = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
            img   = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        # Mild brightness/contrast
        if random.random() < 0.4:
            factor = random.uniform(0.85, 1.15)
            img    = np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)
        # Random vertical flip
        if random.random() < 0.3:
            img = np.flipud(img).copy()
        return img


class FullMammoDataset(Dataset):
    """Full-mammogram dataset using existing preprocessed cache."""
    def __init__(self, df: pd.DataFrame, augment: bool = False,
                 base_dir: str = BASE_DIR):
        self.df      = df.reset_index(drop=True)
        self.augment = augment
        self.base_dir= base_dir

    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        row   = self.df.iloc[idx]
        label = int(row["binary_target"])
        path  = str(row["preprocessed_path"])
        if not os.path.isabs(path):
            path = os.path.join(self.base_dir, path)
        try:
            img = preprocess_full_mammo(path)
        except Exception:
            img = np.zeros((224, 224, 3), dtype=np.uint8)

        if self.augment:
            img = self._augment(img)
        return to_tensor(img), torch.tensor(label, dtype=torch.float32)

    def _augment(self, img: np.ndarray) -> np.ndarray:
        if random.random() < 0.5:
            img = np.fliplr(img).copy()
        if random.random() < 0.4:
            angle = random.uniform(-8, 8)
            h, w  = img.shape[:2]
            M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
            img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        if random.random() < 0.4:
            factor = random.uniform(0.88, 1.12)
            img = np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)
        return img


# ─────────────────────────────────────────────────────────────────────────────
# Step 4 — Training engine
# ─────────────────────────────────────────────────────────────────────────────

def build_model(arch: str, pretrained_ckpt: str = None, freeze_backbone: bool = False):
    """Build a timm model, optionally loading from existing checkpoint."""
    model = timm.create_model(arch, pretrained=False, num_classes=1)

    if pretrained_ckpt and os.path.exists(pretrained_ckpt):
        ckpt = torch.load(pretrained_ckpt, map_location="cpu", weights_only=False)
        state = ckpt.get("model_state_dict", ckpt)
        try:
            model.load_state_dict(state, strict=True)
            print(f"  Loaded checkpoint: {os.path.basename(pretrained_ckpt)}")
        except RuntimeError:
            # Different head size — load backbone only
            new_state = {k: v for k, v in state.items() if not k.startswith("head")}
            model.load_state_dict(new_state, strict=False)
            print(f"  Loaded backbone from {os.path.basename(pretrained_ckpt)} (head reinitialised)")
    else:
        # Load ImageNet pretrained via timm cache
        try:
            model = timm.create_model(arch, pretrained=True, num_classes=1)
            print(f"  Loaded ImageNet weights for {arch}")
        except Exception as e:
            print(f"  Warning: cannot load pretrained weights ({e}). Using random init.")

    if freeze_backbone:
        for name, param in model.named_parameters():
            if "head" not in name and "classifier" not in name:
                param.requires_grad = False
        print("  Backbone frozen (head only)")

    return model


def compute_metrics_fast(y_true, y_prob, threshold=0.381):
    """Quick validation metrics."""
    y_pred = (np.array(y_prob) >= threshold).astype(int)
    auroc  = roc_auc_score(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    brier  = brier_score_loss(y_true, y_prob)
    bal_acc= balanced_accuracy_score(y_true, y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return dict(auroc=auroc, pr_auc=pr_auc, brier=brier,
                bal_acc=bal_acc, sensitivity=sens, specificity=spec)


def train_one_epoch(model, loader, optimizer, pos_weight, device):
    model.train()
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]).to(device))
    total_loss, correct, n = 0.0, 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(imgs).squeeze(-1)
        loss   = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(labels)
        correct += ((torch.sigmoid(logits) >= 0.5) == labels.bool()).sum().item()
        n += len(labels)
    return total_loss / n, correct / n


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_logits, all_labels = [], []
    for imgs, labels in loader:
        logits = model(imgs.to(device)).squeeze(-1)
        all_logits.extend(logits.cpu().numpy().tolist())
        all_labels.extend(labels.numpy().tolist())
    probs  = torch.sigmoid(torch.tensor(all_logits)).numpy()
    labels = np.array(all_labels)
    return probs, labels


def select_threshold_youden(y_true, y_prob):
    from sklearn.metrics import roc_curve
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    j = tpr - fpr
    best_idx = np.argmax(j)
    return float(thresholds[best_idx])


def temperature_scale(val_logits, val_labels):
    """Find optimal temperature T on val set."""
    import scipy.optimize as opt
    logits = torch.tensor(val_logits, dtype=torch.float32)
    labels = torch.tensor(val_labels, dtype=torch.float32)
    def nll(T):
        probs = torch.sigmoid(logits / T[0])
        probs = torch.clamp(probs, 1e-7, 1 - 1e-7)
        return (-labels * torch.log(probs) - (1-labels)*torch.log(1-probs)).mean().item()
    res = opt.minimize(nll, x0=[1.0], bounds=[(0.1, 10.0)], method="L-BFGS-B")
    return float(res.x[0])


def train_experiment(exp_id, arch, train_ds, val_ds, test_ds,
                     pretrained_ckpt=None, freeze_epochs=0,
                     lr_bb=1e-4, lr_head=1e-3,
                     epochs=12, batch_size=16,
                     pos_weight=1.27, patience=5,
                     size=224, input_type="roi_crop"):
    """Full training loop for one experiment."""
    sep = "-" * 60
    print(f"\n{sep}")
    print(f"  Experiment: {exp_id}  |  arch={arch}  |  input={input_type}  |  size={size}")
    print(sep)

    device = torch.device("cpu")
    model  = build_model(arch, pretrained_ckpt, freeze_backbone=(freeze_epochs > 0))
    model  = model.to(device)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0, pin_memory=False)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False)

    def make_optimizer(frozen_bb=False):
        if frozen_bb:
            params = [p for p in model.parameters() if p.requires_grad]
            return AdamW(params, lr=lr_head, weight_decay=0.05)
        # Differential LR
        bb_params   = [p for n, p in model.named_parameters() if "head" not in n and "classifier" not in n]
        head_params = [p for n, p in model.named_parameters() if "head"     in n or  "classifier"     in n]
        return AdamW([
            {"params": bb_params,   "lr": lr_bb,   "weight_decay": 0.05},
            {"params": head_params, "lr": lr_head, "weight_decay": 0.01},
        ])

    optimizer = make_optimizer(frozen_bb=(freeze_epochs > 0))
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    best_auroc = 0.0
    best_epoch = 0
    no_improve = 0
    best_ckpt_path = os.path.join(IMPR_DIR, f"{exp_id}_best.pt")
    history = []

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        # Unfreeze backbone after freeze_epochs
        if epoch == freeze_epochs + 1 and freeze_epochs > 0:
            print(f"  → Epoch {epoch}: Unfreezing backbone with lr={lr_bb}")
            for param in model.parameters():
                param.requires_grad = True
            optimizer = make_optimizer(frozen_bb=False)
            scheduler = CosineAnnealingLR(optimizer, T_max=epochs - freeze_epochs, eta_min=1e-6)

        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, pos_weight, device)
        val_probs, val_labels = evaluate(model, val_loader, device)
        scheduler.step()

        metrics = compute_metrics_fast(val_labels, val_probs)
        elapsed = time.time() - t0

        print(f"  Epoch {epoch:2d}/{epochs} | loss={train_loss:.4f} acc={train_acc:.3f} | "
              f"Val AUROC={metrics['auroc']:.4f} PR-AUC={metrics['pr_auc']:.4f} "
              f"Brier={metrics['brier']:.4f} | {elapsed:.0f}s")

        row = {"epoch": epoch, "train_loss": round(train_loss,4),
               "train_acc": round(train_acc,4), **{k: round(v,4) for k,v in metrics.items()}}
        history.append(row)

        if metrics["auroc"] > best_auroc:
            best_auroc = metrics["auroc"]
            best_epoch = epoch
            no_improve = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_metrics": metrics,
                "optimizer_state_dict": optimizer.state_dict(),
            }, best_ckpt_path)
            print(f"    ★ New best AUROC={best_auroc:.4f} — checkpoint saved")
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  Early stopping at epoch {epoch} (no improvement for {patience} epochs)")
                break

    # Save training history
    hist_df = pd.DataFrame(history)
    hist_df.to_csv(os.path.join(IMPR_DIR, f"{exp_id}_history.csv"), index=False)

    # Load best checkpoint for final validation
    ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    val_probs, val_labels = evaluate(model, val_loader, device)
    val_logits = np.log(np.clip(val_probs, 1e-7, 1-1e-7) / (1 - np.clip(val_probs, 1e-7, 1-1e-7)))

    # Temperature calibration on val
    temp = temperature_scale(val_logits, val_labels)
    val_calib = torch.sigmoid(torch.tensor(val_logits) / temp).numpy()
    threshold = select_threshold_youden(val_labels, val_probs)
    val_metrics = compute_metrics_fast(val_labels, val_probs, threshold)

    print(f"\n  Best epoch: {best_epoch}  AUROC: {val_metrics['auroc']:.4f}  Threshold: {threshold:.4f}  T: {temp:.4f}")

    # Test evaluation
    test_probs, test_labels = None, None
    test_metrics = {}
    if test_ds is not None:
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)
        test_probs, test_labels = evaluate(model, test_loader, device)
        test_logits = np.log(np.clip(test_probs, 1e-7, 1-1e-7) / (1 - np.clip(test_probs, 1e-7, 1-1e-7)))
        test_calib  = torch.sigmoid(torch.tensor(test_logits) / temp).numpy()
        test_metrics = compute_metrics_fast(test_labels, test_probs, threshold)
        print(f"  Test AUROC: {test_metrics['auroc']:.4f}  PR-AUC: {test_metrics['pr_auc']:.4f}")

    result = {
        "exp_id":        exp_id,
        "architecture":  arch,
        "input_type":    input_type,
        "resolution":    f"{size}x{size}",
        "loss":          "BCEWithLogitsLoss(pos_weight)",
        "lr_backbone":   lr_bb,
        "lr_head":       lr_head,
        "batch_size":    batch_size,
        "best_epoch":    best_epoch,
        "pos_weight":    pos_weight,
        "temperature":   round(temp, 4),
        "threshold":     round(threshold, 4),
        "val_auroc":     round(val_metrics["auroc"],    4),
        "val_pr_auc":    round(val_metrics["pr_auc"],   4),
        "val_brier":     round(val_metrics["brier"],    4),
        "val_sensitivity": round(val_metrics["sensitivity"], 4),
        "val_specificity": round(val_metrics["specificity"], 4),
        "val_bal_acc":   round(val_metrics["bal_acc"],  4),
        "test_auroc":    round(test_metrics.get("auroc",   0), 4),
        "test_pr_auc":   round(test_metrics.get("pr_auc",  0), 4),
        "test_brier":    round(test_metrics.get("brier",   0), 4),
        "test_sensitivity": round(test_metrics.get("sensitivity", 0), 4),
        "test_specificity": round(test_metrics.get("specificity", 0), 4),
        "checkpoint":    best_ckpt_path,
    }

    # Plot training curves
    plot_training_curves(hist_df, exp_id)

    return result, model, val_probs, val_labels, test_probs, test_labels, temp, threshold


def plot_training_curves(hist_df, exp_id):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), facecolor="#0d1526")
    for ax in axes:
        ax.set_facecolor("#111827")
        ax.tick_params(colors="#94a3b8")
        for sp in ax.spines.values(): sp.set_color("#1e2d4a")
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    axes[0].plot(hist_df["epoch"], hist_df["train_loss"], color="#4f8ef7", lw=2, label="Train Loss")
    axes[0].set_title(f"{exp_id} — Training Loss", color="#e2e8f0")
    axes[0].set_xlabel("Epoch", color="#94a3b8"); axes[0].set_ylabel("BCE Loss", color="#94a3b8")
    axes[0].legend(labelcolor="#e2e8f0", framealpha=0)

    axes[1].plot(hist_df["epoch"], hist_df["auroc"], color="#00c8d4", lw=2, label="Val AUROC")
    if "pr_auc" in hist_df.columns:
        axes[1].plot(hist_df["epoch"], hist_df["pr_auc"], color="#34d399", lw=2, linestyle="--", label="Val PR-AUC")
    axes[1].set_title(f"{exp_id} — Validation Metrics", color="#e2e8f0")
    axes[1].set_xlabel("Epoch", color="#94a3b8"); axes[1].set_ylabel("Score", color="#94a3b8")
    axes[1].legend(labelcolor="#e2e8f0", framealpha=0)

    fig.tight_layout()
    out = os.path.join(PLOTS_DIR, f"training_curves_{exp_id}.png")
    fig.savefig(out, dpi=130, facecolor="#0d1526", bbox_inches="tight")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Step 5 — Full final evaluation (test set, one pass only)
# ─────────────────────────────────────────────────────────────────────────────

def final_test_evaluation(model, test_ds, threshold, temperature,
                          exp_id, arch, input_type, size, batch_size=16):
    from sklearn.metrics import roc_curve, precision_recall_curve
    from sklearn.calibration import calibration_curve
    from sklearn.utils import resample

    device = torch.device("cpu")
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_probs, test_labels = evaluate(model, test_loader, device)
    test_logits = np.log(np.clip(test_probs, 1e-7, 1-1e-7) / (1 - np.clip(test_probs, 1e-7, 1-1e-7)))
    test_calib  = torch.sigmoid(torch.tensor(test_logits) / temperature).numpy()

    y_pred = (test_probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(test_labels, y_pred, labels=[0,1]).ravel()

    metrics = {
        "auroc":             float(roc_auc_score(test_labels, test_probs)),
        "pr_auc":            float(average_precision_score(test_labels, test_probs)),
        "accuracy":          float(accuracy_score(test_labels, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(test_labels, y_pred)),
        "precision":         float(precision_score(test_labels, y_pred, zero_division=0)),
        "recall":            float(recall_score(test_labels, y_pred, zero_division=0)),
        "sensitivity":       float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0,
        "specificity":       float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
        "f1":                float(f1_score(test_labels, y_pred, zero_division=0)),
        "brier_score":       float(brier_score_loss(test_labels, test_calib)),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
        "threshold": threshold, "temperature": temperature,
        "n_test": len(test_labels), "n_positive": int(test_labels.sum()),
    }

    # Bootstrap 95% CI for AUROC
    boot_aurocs = []
    for _ in range(500):
        idx = resample(np.arange(len(test_labels)), random_state=random.randint(0,99999))
        if len(np.unique(test_labels[idx])) < 2: continue
        boot_aurocs.append(roc_auc_score(test_labels[idx], test_probs[idx]))
    if boot_aurocs:
        metrics["auroc_ci_lo"] = float(np.percentile(boot_aurocs, 2.5))
        metrics["auroc_ci_hi"] = float(np.percentile(boot_aurocs, 97.5))

    # Save metrics
    jpath = os.path.join(IMPR_DIR, f"final_test_metrics_{exp_id}.json")
    with open(jpath, "w") as f: json.dump(metrics, f, indent=2)

    # Save predictions
    pred_df = pd.DataFrame({
        "binary_target":          test_labels,
        "raw_probability":        np.round(test_probs,  6),
        "calibrated_probability": np.round(test_calib,  6),
        "predicted_class":        y_pred,
    })
    pred_df.to_csv(os.path.join(IMPR_DIR, f"final_test_predictions_{exp_id}.csv"), index=False)

    # Plots
    _plot_roc_pr(test_labels, test_probs, exp_id, metrics["auroc"])
    _plot_confusion(test_labels, y_pred, exp_id)
    _plot_calibration(test_labels, test_calib, exp_id)

    print(f"\n  ── Final Test Results ({exp_id}) ──")
    for k, v in metrics.items():
        if isinstance(v, float): print(f"  {k}: {v:.4f}")
        elif isinstance(v, int): print(f"  {k}: {v}")

    return metrics


def _plot_roc_pr(y_true, y_prob, exp_id, auroc):
    from sklearn.metrics import roc_curve, precision_recall_curve
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor="#0d1526")
    colors = ["#4f8ef7", "#00c8d4"]
    for ax in axes:
        ax.set_facecolor("#111827")
        ax.tick_params(colors="#94a3b8")
        for sp in ax.spines.values(): sp.set_color("#1e2d4a")
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    axes[0].plot(fpr, tpr, color=colors[0], lw=2.5, label=f"AUC={auroc:.4f}")
    axes[0].plot([0,1],[0,1],"--",color="#64748b",lw=1)
    axes[0].fill_between(fpr, tpr, alpha=0.1, color=colors[0])
    axes[0].set_title(f"ROC Curve — {exp_id}", color="#e2e8f0")
    axes[0].set_xlabel("FPR", color="#94a3b8"); axes[0].set_ylabel("TPR", color="#94a3b8")
    axes[0].legend(labelcolor="#e2e8f0", framealpha=0)

    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    ap = average_precision_score(y_true, y_prob)
    axes[1].plot(rec, prec, color=colors[1], lw=2.5, label=f"AP={ap:.4f}")
    axes[1].axhline(y_true.mean(), color="#64748b", linestyle="--", lw=1)
    axes[1].fill_between(rec, prec, alpha=0.1, color=colors[1])
    axes[1].set_title(f"Precision-Recall — {exp_id}", color="#e2e8f0")
    axes[1].set_xlabel("Recall", color="#94a3b8"); axes[1].set_ylabel("Precision", color="#94a3b8")
    axes[1].legend(labelcolor="#e2e8f0", framealpha=0)

    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, f"roc_pr_{exp_id}.png"), dpi=130, facecolor="#0d1526", bbox_inches="tight")
    plt.close(fig)


def _plot_confusion(y_true, y_pred, exp_id):
    from sklearn.metrics import ConfusionMatrixDisplay
    fig, ax = plt.subplots(figsize=(5, 5), facecolor="#0d1526")
    ax.set_facecolor("#111827")
    cm = confusion_matrix(y_true, y_pred, labels=[0,1])
    disp = ConfusionMatrixDisplay(cm, display_labels=["Benign","Malignant"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"Confusion Matrix — {exp_id}", color="#e2e8f0", pad=10)
    ax.tick_params(colors="#94a3b8")
    fig.savefig(os.path.join(PLOTS_DIR, f"confusion_{exp_id}.png"), dpi=130, facecolor="#0d1526", bbox_inches="tight")
    plt.close(fig)


def _plot_calibration(y_true, y_calib, exp_id):
    from sklearn.calibration import calibration_curve
    fig, ax = plt.subplots(figsize=(6, 5), facecolor="#0d1526")
    ax.set_facecolor("#111827")
    ax.tick_params(colors="#94a3b8")
    for sp in ax.spines.values(): sp.set_color("#1e2d4a")
    prob_true, prob_pred = calibration_curve(y_true, y_calib, n_bins=10)
    ax.plot(prob_pred, prob_true, "s-", color="#4f8ef7", lw=2, markersize=5, label="Model")
    ax.plot([0,1],[0,1],"--",color="#64748b",lw=1,label="Perfect")
    ax.set_title(f"Calibration — {exp_id}", color="#e2e8f0")
    ax.set_xlabel("Mean Predicted Prob", color="#94a3b8")
    ax.set_ylabel("Fraction of Positives", color="#94a3b8")
    ax.legend(labelcolor="#e2e8f0", framealpha=0)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, f"calibration_{exp_id}.png"), dpi=130, facecolor="#0d1526", bbox_inches="tight")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Step 6 — Experiment comparison plot
# ─────────────────────────────────────────────────────────────────────────────

def plot_experiment_comparison(results):
    baseline_auroc = 0.6372
    ids    = [r["exp_id"] for r in results]
    v_auc  = [r["val_auroc"] for r in results]
    t_auc  = [r["test_auroc"] for r in results]

    fig, ax = plt.subplots(figsize=(12, 5), facecolor="#0d1526")
    ax.set_facecolor("#111827")
    ax.tick_params(colors="#94a3b8")
    for sp in ax.spines.values(): sp.set_color("#1e2d4a")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    x = np.arange(len(ids))
    w = 0.35
    ax.bar(x - w/2, v_auc, w, label="Val AUROC",  color="#4f8ef7", edgecolor="none")
    ax.bar(x + w/2, t_auc, w, label="Test AUROC", color="#00c8d4", edgecolor="none")
    ax.axhline(baseline_auroc, color="#f87171", linestyle="--", lw=1.5, label=f"Baseline Test AUROC={baseline_auroc}")
    ax.set_xticks(x); ax.set_xticklabels(ids, color="#94a3b8", rotation=20, ha="right")
    ax.set_ylabel("AUROC", color="#94a3b8")
    ax.set_title("Experiment Comparison — Val vs Test AUROC", color="#e2e8f0")
    ax.legend(labelcolor="#e2e8f0", framealpha=0)
    ax.set_ylim(0.5, 1.0)

    for bar in ax.patches:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.005, f"{h:.3f}",
                ha="center", va="bottom", color="#e2e8f0", fontsize=8, fontweight="bold")

    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "experiment_comparison.png"), dpi=130, facecolor="#0d1526", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved experiment_comparison.png")


# ─────────────────────────────────────────────────────────────────────────────
# Step 7 — Main driver
# ─────────────────────────────────────────────────────────────────────────────

def main():
    sep = "=" * 68
    print(f"\n{sep}")
    print("  MammoScan AI — Autonomous Model Improvement")
    print(sep)

    # ── 1. Load splits ───────────────────────────────────────────────────────
    print("\n[1] Loading existing patient-level splits …")
    train_full = pd.read_csv(os.path.join(BASE_DIR, "outputs/splits/train.csv"))
    val_full   = pd.read_csv(os.path.join(BASE_DIR, "outputs/splits/val.csv"))
    test_full  = pd.read_csv(os.path.join(BASE_DIR, "outputs/splits/test.csv"))
    print(f"  Full mammo — train:{len(train_full)}  val:{len(val_full)}  test:{len(test_full)}")

    # ── 2. Build ROI crop manifests ──────────────────────────────────────────
    print("\n[2] Building ROI crop manifests …")
    roi_train, roi_val, roi_test = build_roi_manifest()
    print(f"  ROI crops  — train:{len(roi_train)}  val:{len(roi_val)}  test:{len(roi_test)}")

    # Class weights for ROI crops
    n_pos = roi_train["binary_target"].sum()
    n_neg = len(roi_train) - n_pos
    roi_pos_weight = n_neg / n_pos if n_pos > 0 else 1.27
    print(f"  ROI pos_weight: {roi_pos_weight:.3f} ({n_neg} neg / {n_pos} pos)")

    # Existing champion checkpoint
    champion_ckpt = os.path.join(BASE_DIR, "outputs/checkpoints/mammoscan_selected_best.pt")

    results = []

    # ────────────────────────────────────────────────────────────────────────
    # Exp-A: ConvNeXt-Tiny + ROI crops 224x224
    # This is the highest-impact experiment (focused lesion input)
    # ────────────────────────────────────────────────────────────────────────
    print("\n" + "─"*68)
    print("  EXP-A: ConvNeXt-Tiny | ROI Crops | 224x224 | Cosine LR | Augmentation")
    print("─"*68)

    ds_a_train = ROICropDataset(roi_train, size=224, augment=True)
    ds_a_val   = ROICropDataset(roi_val,   size=224, augment=False)
    ds_a_test  = ROICropDataset(roi_test,  size=224, augment=False)

    result_a, model_a, vp_a, vl_a, tp_a, tl_a, temp_a, thresh_a = train_experiment(
        exp_id="ExpA_convnext_roi224",
        arch="convnext_tiny",
        train_ds=ds_a_train, val_ds=ds_a_val, test_ds=ds_a_test,
        pretrained_ckpt=champion_ckpt,
        freeze_epochs=2,
        lr_bb=5e-5, lr_head=5e-4,
        epochs=12, batch_size=16,
        pos_weight=roi_pos_weight, patience=5,
        size=224, input_type="roi_crop",
    )
    results.append(result_a)

    # ────────────────────────────────────────────────────────────────────────
    # Exp-B: EfficientNetV2-S + ROI crops 224x224 (architecture comparison)
    # ────────────────────────────────────────────────────────────────────────
    print("\n" + "─"*68)
    print("  EXP-B: EfficientNetV2-S | ROI Crops | 224x224 | Fresh pretrained")
    print("─"*68)

    ds_b_train = ROICropDataset(roi_train, size=224, augment=True,  cache_dir=os.path.join(CROP_CACHE_DIR, "effv2"))
    ds_b_val   = ROICropDataset(roi_val,   size=224, augment=False, cache_dir=os.path.join(CROP_CACHE_DIR, "effv2"))
    ds_b_test  = ROICropDataset(roi_test,  size=224, augment=False, cache_dir=os.path.join(CROP_CACHE_DIR, "effv2"))

    effv2_ckpt = os.path.join(BASE_DIR, "outputs/checkpoints/efficientnetv2_s_best.pt")
    result_b, model_b, vp_b, vl_b, tp_b, tl_b, temp_b, thresh_b = train_experiment(
        exp_id="ExpB_effv2_roi224",
        arch="efficientnetv2_s",
        train_ds=ds_b_train, val_ds=ds_b_val, test_ds=ds_b_test,
        pretrained_ckpt=effv2_ckpt,
        freeze_epochs=2,
        lr_bb=5e-5, lr_head=5e-4,
        epochs=12, batch_size=16,
        pos_weight=roi_pos_weight, patience=5,
        size=224, input_type="roi_crop",
    )
    results.append(result_b)

    # ────────────────────────────────────────────────────────────────────────
    # Exp-C: ConvNeXt-Tiny + Full mammogram 224x224 + cosine LR (better baseline)
    # ────────────────────────────────────────────────────────────────────────
    print("\n" + "─"*68)
    print("  EXP-C: ConvNeXt-Tiny | Full Mammo | 224x224 | Cosine LR + Augmentation")
    print("─"*68)

    ds_c_train = FullMammoDataset(train_full, augment=True)
    ds_c_val   = FullMammoDataset(val_full,   augment=False)
    ds_c_test  = FullMammoDataset(test_full,  augment=False)

    result_c, model_c, vp_c, vl_c, tp_c, tl_c, temp_c, thresh_c = train_experiment(
        exp_id="ExpC_convnext_full224",
        arch="convnext_tiny",
        train_ds=ds_c_train, val_ds=ds_c_val, test_ds=ds_c_test,
        pretrained_ckpt=champion_ckpt,
        freeze_epochs=2,
        lr_bb=3e-5, lr_head=3e-4,
        epochs=12, batch_size=16,
        pos_weight=1.27, patience=5,
        size=224, input_type="full_mammogram",
    )
    results.append(result_c)

    # ────────────────────────────────────────────────────────────────────────
    # Select best experiment by validation AUROC
    # ────────────────────────────────────────────────────────────────────────
    print(f"\n{sep}")
    print("  EXPERIMENT SELECTION (validation AUROC, never test)")
    print(sep)

    best_result = max(results, key=lambda r: r["val_auroc"])
    print(f"\n  Best experiment: {best_result['exp_id']}")
    print(f"  Val AUROC: {best_result['val_auroc']:.4f}")
    print(f"  Test AUROC: {best_result['test_auroc']:.4f}")
    print(f"  Threshold: {best_result['threshold']:.4f}  |  Temperature: {best_result['temperature']:.4f}")

    # ── Determine which model/data to use for final evaluation ───────────────
    model_map = {
        "ExpA_convnext_roi224":  (model_a, ds_a_test, temp_a, thresh_a),
        "ExpB_effv2_roi224":     (model_b, ds_b_test, temp_b, thresh_b),
        "ExpC_convnext_full224": (model_c, ds_c_test, temp_c, thresh_c),
    }
    best_id = best_result["exp_id"]
    best_model, best_test_ds, best_temp, best_thresh = model_map[best_id]

    # ── Final single-pass test evaluation ────────────────────────────────────
    print(f"\n[Final] Running single-pass test evaluation for {best_id} …")
    final_metrics = final_test_evaluation(
        best_model, best_test_ds, best_thresh, best_temp,
        best_id, best_result["architecture"], best_result["input_type"],
        int(best_result["resolution"].split("x")[0]),
    )

    # ── Save experiment comparison CSV ───────────────────────────────────────
    comp_path = os.path.join(IMPR_DIR, "experiment_comparison.csv")
    pd.DataFrame(results).to_csv(comp_path, index=False)
    print(f"\n  Saved experiment_comparison.csv")

    # ── Plot comparison ───────────────────────────────────────────────────────
    plot_experiment_comparison(results)

    # ── Save final model config ───────────────────────────────────────────────
    final_config = {
        "source_experiment": best_id,
        "model_name":        best_result["architecture"],
        "timm_backbone":     best_result["architecture"],
        "input_type":        best_result["input_type"],
        "resolution":        best_result["resolution"],
        "checkpoint_path":   best_result["checkpoint"],
        "threshold":         best_thresh,
        "temperature":       best_temp,
        "val_auroc":         best_result["val_auroc"],
        "test_auroc":        final_metrics["auroc"],
        "baseline_test_auroc": 0.6372,
        "improvement":       round(final_metrics["auroc"] - 0.6372, 4),
    }
    with open(os.path.join(IMPR_DIR, "final_model_config.json"), "w") as f:
        json.dump(final_config, f, indent=2)
    with open(os.path.join(IMPR_DIR, "final_test_metrics.json"), "w") as f:
        json.dump(final_metrics, f, indent=2)

    # ── Print final summary ───────────────────────────────────────────────────
    print(f"\n{sep}")
    print("  IMPROVEMENT SUMMARY")
    print(sep)
    print(f"  Baseline test AUROC : 0.6372")
    print(f"  New test AUROC      : {final_metrics['auroc']:.4f}")
    print(f"  Improvement         : {final_metrics['auroc']-0.6372:+.4f}")
    print(f"\n  Selected experiment : {best_id}")
    print(f"  Input type          : {best_result['input_type']}")
    print(f"  Architecture        : {best_result['architecture']}")
    print(f"  Threshold           : {best_thresh:.4f}")
    print(f"  Temperature         : {best_temp:.4f}")
    print(f"\n  Outputs saved to: {IMPR_DIR}/")
    print(f"{sep}\n")

    return results, final_config, final_metrics


if __name__ == "__main__":
    main()
