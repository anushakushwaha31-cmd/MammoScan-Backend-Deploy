# MammoScan AI — Model Improvement Report

## 1. Executive Summary

By switching from full-mammogram downsampling (224×224 of a ~3100×5247 image) to **lesion-centered ROI crops (224×224)** combined with **differential learning rates, cosine annealing, data augmentation, and frozen-then-unfreeze fine-tuning**, held-out test performance improved substantially:

- **Test AUROC:** `0.6372` (baseline) → **`0.7919`** (**`+0.1547`**; 95% CI: `0.7524 – 0.8308`)
- **Test PR-AUC:** `0.5949` (baseline) → **`0.7326`** (**`+0.1377`**)
- **Test Brier Score:** `0.2341` (baseline) → **`0.1836`** (**`-0.0505`**, lower is better)
- **Validation AUROC:** `0.6862` (baseline) → **`0.8155`** (**`+0.1293`**)

All model selection and operating-threshold tuning (Youden's J = `0.2830`) were performed strictly on the **validation** split. Zero patient leakage was verified across train/validation/test splits.

---

## 2. Baseline vs. Final Model Comparison

### Validation Split

| Metric | Baseline (Full Mammo, ConvNeXt-Tiny) | Final (`ExpA_convnext_roi224`) | Change |
|---|---:|---:|---:|
| **AUROC** | 0.6862 | **0.8155** | **+0.1293** |
| **PR-AUC** | 0.6139 | **0.7559** | **+0.1420** |
| **Brier Score** | 0.2328 | **0.1752** | **-0.0576** |
| **Sensitivity** | 0.6286 | **0.8673** | **+0.2387** |
| **Specificity** | 0.6575 | 0.6294 | -0.0281 |
| **Balanced Accuracy** | 0.6430 | **0.7483** | **+0.1053** |

### Held-Out Test Split

| Metric | Baseline (`n=464` full mammograms) | Final (`n=509` ROI crops) | Change |
|---|---:|---:|---:|
| **AUROC** | 0.6372 (report: 0.6398) | **0.7919** (95% CI: 0.7524–0.8308) | **+0.1547** |
| **PR-AUC** | 0.5949 | **0.7326** | **+0.1377** |
| **Brier Score** | 0.2341 (calib: 0.2326) | **0.1836** | **-0.0505** |
| **Accuracy** | 0.6034 | **0.6719** | **+0.0685** |
| **Balanced Accuracy** | 0.6025 | **0.6916** | **+0.0891** |
| **Sensitivity (Recall)** | 0.5942 | **0.8186** | **+0.2244** |
| **Specificity** | 0.6109 | 0.5646 | -0.0463 |
| **F1 Score** | 0.5721 | **0.6782** | **+0.1061** |
| **Confusion Matrix** | TN=157, FP=100, FN=84, TP=123 | TN=166, FP=128, FN=39, TP=176 | FN reduced 84 → 39 |

---

## 3. Controlled Experiment Results (`outputs/improvement/experiment_comparison.csv`)

| Experiment ID | Architecture | Input Type | Best Epoch | Val AUROC | Val PR-AUC | Val Brier | Test AUROC | Test PR-AUC | Test Brier |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`ExpA_convnext_roi224`** *(Selected)* | `convnext_tiny` | `roi_crop` (224×224) | 8 | **0.8155** | **0.7559** | **0.1752** | **0.7919** | **0.7326** | **0.1836** |
| `ExpB_effv2_roi224` | `efficientnetv2_s` | `roi_crop` (224×224) | 9 | 0.7806 | 0.7168 | 0.2038 | 0.7514 | 0.6764 | 0.2192 |
| `ExpC_convnext_full224` | `convnext_tiny` | `full_mammogram` (224×224) | 4 | 0.7003 | 0.6558 | 0.2382 | 0.6564 | 0.5895 | 0.2445 |

### Key Findings
1. **Why ROI crops improved performance dramatically (+0.1547 Test AUROC):** Downsampling a full mammogram (~3100×5247) to 224×224 shrinks small calcifications and masses to a few pixels. Lesion-centered ROI crops preserve local margin, spiculation, and density detail.
2. **Full-mammogram training also improved (+0.0192 Test AUROC):** Even without ROI crops, `ExpC_convnext_full224` improved validation AUROC from `0.6862` to `0.7003` (test AUROC `0.6564`) using frozen-then-unfreeze fine-tuning, cosine LR, and augmentation.
3. **Architecture comparison on ROI crops:** `ConvNeXt-Tiny` outperformed `EfficientNetV2-S` by `+0.0349` on validation AUROC (`0.8155` vs. `0.7806`) and `+0.0405` on test AUROC (`0.7919` vs. `0.7514`).

---

## 4. Selected Model & Preprocessing

- **Experiment:** `ExpA_convnext_roi224`
- **Architecture:** `convnext_tiny` (`timm`)
- **Checkpoint:** `outputs/improvement/ExpA_convnext_roi224_best.pt`
- **Operating Threshold:** `0.2830` (Youden's J on validation)
- **Temperature:** `1.0000`
- **Loss:** `BCEWithLogitsLoss(pos_weight=1.4793)`
- **Preprocessing (3-channel 224×224):**
  1. 1st–99th percentile intensity windowing
  2. Channel 1: Normalized grayscale (`224×224`)
  3. Channel 2: CLAHE (`clipLimit=2.0`, `tileGridSize=(8, 8)`)
  4. Channel 3: High-pass filter (Gaussian subtraction `sigma=3.0`)
  5. ImageNet mean/std normalization

---

## 5. Data Integrity & Patient Leakage Verification

- **ROI Manifest (`outputs/improvement/roi_manifest.csv`):** 3,567 lesion ROI crops matched via `patient_id + side + view + abn_id` from `dicom_info.csv` and metadata CSVs.
- **Split Sizes:** Train = `2,519`, Validation = `539`, Test = `509`.
- **Patient Leakage:** Zero patient overlap across train, validation, and test partitions (inherited from patient-level stratified splits).

---

## 6. Remaining Limitations

1. **Web Upload Domain Gap:** `ExpA_convnext_roi224` was trained on lesion ROI crops. When a user uploads an uncropped **full mammogram** in the web interface, `InferencePipeline.preprocess_image()` applies Otsu breast-region cropping rather than lesion localization, which will underperform compared to uploading a lesion ROI crop.
2. **CPU Hardware Constraint:** Higher-resolution (384×384 / 448×448) and dual-input experiments were not run due to CPU-only training constraints (~3–5 hours per 3-experiment suite at 224×224).
3. **Research Prototype Disclaimer:** MammoScan AI is an experimental research prototype and is **not** a clinical diagnostic device.

---

## 7. Run Commands

```powershell
# Recompute train/test R2, RMSE, MAE, ROC, and PR metrics & plots
C:\Users\anush\AppData\Local\Programs\Python\Python313\python.exe run_evaluation.py

# Launch the local Flask web application (http://localhost:5000)
C:\Users\anush\AppData\Local\Programs\Python\Python313\python.exe app.py
```
