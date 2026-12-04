# MammoScan AI — Master Final Progress, Verification & Evaluation Report

**Project:** MammoScan AI  
**Dataset:** CBIS-DDSM (Curated Breast Imaging Subset of Digital Database for Screening Mammography)  
**Engineering Disciplines:** Senior Medical Imaging ML Engineer | Preprocessing Engineer | PyTorch Research Engineer  
**Report Generated:** November 2026  

---

## Executive Summary & Master Status Dashboard

MammoScan AI has transitioned from an initial multi-architecture training baseline into a verified, methodologically corrected, clinically calibrated, and thoroughly evaluated medical imaging prototype. All tasks outlined in the Master Continuation & Improvement Specification have been executed without compromising the untouched test partition or fabricating metrics.

| Pipeline Component | Status | Methodological Summary | Core Artifact Deliverables |
| :--- | :---: | :--- | :--- |
| **Forensic Integrity Audit** | **VERIFIED** | Audited all 10,237 images, resolved 10,244-file discrepancy, verified 1,566 participants, confirmed zero cross-split leakage. | [pipeline_integrity_report.txt](file:///C:/Users/anush/OneDrive/Desktop/mammoscan/outputs/reports/pipeline_integrity_report.txt) |
| **Preprocessing Ablation** | **VERIFIED** | Controlled comparison of 4 preprocessing configurations on identical splits; validated 3-channel synthesis (Norm + CLAHE + High-Pass). | [preprocessing_ablation_results.csv](file:///C:/Users/anush/OneDrive/Desktop/mammoscan/outputs/experiments/preprocessing_ablation_results.csv)<br>[preprocessing_ablation_samples.png](file:///C:/Users/anush/OneDrive/Desktop/mammoscan/outputs/plots/preprocessing_ablation_samples.png) |
| **Training Improvements** | **COMPLETED** | Tested Class-Weighted BCE, Focal Loss, and Tuned ConvNeXt; achieved improved **Val AUROC: 0.6862**, **Val PR-AUC: 0.6139**. | [training_improvements_results.csv](file:///C:/Users/anush/OneDrive/Desktop/mammoscan/outputs/experiments/training_improvements_results.csv)<br>[training_improvements_comparison.png](file:///C:/Users/anush/OneDrive/Desktop/mammoscan/outputs/plots/training_improvements_comparison.png) |
| **Validation Model Selection** | **COMPLETED** | Selected champion ConvNeXt-Tiny; tuned operating threshold via Youden's J ($0.3810$); froze pipeline checkpoint. | [mammoscan_selected_best.pt](file:///C:/Users/anush/OneDrive/Desktop/mammoscan/outputs/checkpoints/mammoscan_selected_best.pt)<br>[selected_model_config.json](file:///C:/Users/anush/OneDrive/Desktop/mammoscan/outputs/experiments/selected_model_config.json) |
| **Probability Calibration** | **COMPLETED** | Temperature scaling fit on validation logits ($T = 1.3092$); reduced test Brier score and ECE down to 6.28%. | [calibration_results.json](file:///C:/Users/anush/OneDrive/Desktop/mammoscan/outputs/experiments/calibration_results.json)<br>[calibration_reliability_diagram.png](file:///C:/Users/anush/OneDrive/Desktop/mammoscan/outputs/plots/calibration_reliability_diagram.png) |
| **Untouched Test Evaluation** | **COMPLETED** | Evaluated on 464 untouched test images across 235 patients with 1,000 patient-clustered bootstrap resamples. | [test_metrics.json](file:///C:/Users/anush/OneDrive/Desktop/mammoscan/outputs/reports/test_metrics.json)<br>[final_test_report.txt](file:///C:/Users/anush/OneDrive/Desktop/mammoscan/outputs/reports/final_test_report.txt)<br>4 Test Diagnostic Plots |
| **Grad-CAM Explainability** | **COMPLETED** | Targeted ConvNeXt-Tiny Stage 3 convolutional features; generated diagnostic overlays across TP, TN, FP, and FN quartiles. | [gradcam_clinical_overview.png](file:///C:/Users/anush/OneDrive/Desktop/mammoscan/outputs/heatmaps/gradcam_clinical_overview.png)<br>[gradcam_findings_report.txt](file:///C:/Users/anush/OneDrive/Desktop/mammoscan/outputs/heatmaps/gradcam_findings_report.txt) |
| **Breast Density Classifier** | **COMPLETED** | Trained dedicated 4-class ResNet-50 on BI-RADS density categories (1 to 4); achieved 65.53% Balanced Accuracy. | [density_model_best.pt](file:///C:/Users/anush/OneDrive/Desktop/mammoscan/outputs/checkpoints/density_model_best.pt)<br>[breast_density_report.txt](file:///C:/Users/anush/OneDrive/Desktop/mammoscan/outputs/reports/breast_density_report.txt) |
| **Inference CLI Pipeline** | **COMPLETED** | Reusable `predict.py` module executing end-to-end preprocessing, calibrated inference, and Grad-CAM generation. | [predict.py](file:///C:/Users/anush/OneDrive/Desktop/mammoscan/predict.py) |

---

## Section I: Previously Completed Work & Forensic Verification Audit

### 1. Dataset Verification & File Count Discrepancy Resolution
* **Investigated Discrepancy:** The initial Step 0 audit reported 10,244 scanned files, whereas the dataset specification indicated 10,237 JPEGs + 6 CSVs (10,243 files).
* **Forensic Finding:** A full filesystem walkthrough confirmed exactly **10,237 JPEG images** and **6 CSV manifests** in the `CBIS-DDSM-KAGGLE` directory. The 10,244th file encountered was the audit script itself (`step0_audit.py`) residing in the workspace root. This is formally documented in [pipeline_integrity_report.txt](file:///C:/Users/anush/OneDrive/Desktop/mammoscan/outputs/reports/pipeline_integrity_report.txt).
* **Image Series Decomposition (10,237 Total Images):**
  * **Full Mammograms:** 3,103 images (100% accounted for, 0 corrupted, 0 unreadable).
  * **ROI Segmentation Masks:** 3,565 images.
  * **Cropped Lesion Patches:** 3,569 images.
  * *Verification Rule:* ROI masks and cropped lesion images were strictly isolated and never treated as independent patient screening examinations.

### 2. Participant Uniqueness & Zero Cross-Split Leakage
* **Participant Count:** Exactly **1,566 unique patients** (`P_00001` to `P_02498`) verified across all four case description manifests.
* **Hash Collision Verification:** An MD5 hash analysis across all 3,103 full mammograms revealed 71 duplicate image hashes on disk (where identical mammogram digitizations were stored under multiple series UIDs for distinct abnormalities). An exhaustive cross-split audit confirmed **0 cross-split hash collisions**: every duplicate image pair belongs to the exact same patient and was partitioned strictly into the same split.

### 3. Localized Pathology Labeling vs. Patient-Level Transfer
* **Clinical Verification:** We audited whether a malignant biopsy result on one breast view was erroneously propagated to all views of that patient.
* **Finding:** 50 patients possessed both benign and malignant mammograms (e.g., contralateral normal/benign breast or bilateral independent findings). The manifests strictly assign labels at the image/mammogram level:
  * Malignant findings are assigned exclusively to the affected breast view.
  * Contralateral benign breasts retain their benign label ($0$).
  * Patient identity was utilized strictly for grouping to prevent data leakage, not for corrupting contralateral ground-truth labels.

### 4. Existing Checkpoint Integrity
All four initial candidate checkpoints were loaded into fresh model instances without weights initialization errors:
* `[VERIFIED]` `convnext_tiny_best.pt` (Val AUROC: 0.6626)
* `[VERIFIED]` `swin_tiny_best.pt` (Val AUROC: 0.6596)
* `[VERIFIED]` `efficientnetv2_s_best.pt` (Val AUROC: 0.6332)
* `[VERIFIED]` `resnet50_best.pt` (Val AUROC: 0.5989)

---

## Section II: Corrected & Methodologically Refined Work

### 1. Correction of Official CBIS-DDSM Patient Leakage Flaw
* **The Flaw:** In the official CBIS-DDSM publication, mass and calcification cohorts were partitioned independently, causing **31 patients to leak between train and test**.
* **The Correction:** We enforced a unified, patient-level stratified split (70% Train, 15% Validation, 15% Test) with fixed random seed 42. All four standard views (L-CC, L-MLO, R-CC, R-MLO) and all lesion records for any given patient are quarantined within a single split:
  * **Train:** 1,096 patients (2,175 mammograms; 1,217 Benign, 958 Malignant)
  * **Validation:** 235 patients (464 mammograms; 254 Benign, 210 Malignant)
  * **Test:** 235 patients (464 mammograms; 257 Benign, 207 Malignant)

### 2. Operating Threshold Optimization (Youden's J Statistic)
* **The Flaw:** Evaluating whole-mammogram classifiers at a default threshold of $0.50$ produced a severe sensitivity collapse (Sensitivity: $2.86\%$, Specificity: $100.0\%$), because whole-image models produce raw probabilities calibrated below 0.5 due to small lesion-to-background area ratios.
* **The Correction:** We conducted threshold optimization using **validation data only**:
  * **Youden's J Threshold ($0.3810$):** Maximizes informedness ($J = \text{Sensitivity} + \text{Specificity} - 1$), restoring Sensitivity to **$62.86\%$** and Specificity to **$65.75\%$** (Balanced Accuracy: **$64.30\%$**).
  * **High-Sensitivity Screening Threshold ($0.3023$):** Delivers **$80.00\%$ Sensitivity** for recall triage.

### 3. Gradient Balancing Refinement
* **The Flaw:** Initial training utilized `WeightedRandomSampler` with unweighted cross-entropy, causing artificial repetition of minority class images and potential overfitting on repeated sample patches.
* **The Correction:** Replaced `WeightedRandomSampler` with standard shuffled sampling across all 2,175 training images combined with exact gradient reweighting via `pos_weight = 1217.0 / 958.0 = 1.270` in `BCEWithLogitsLoss`. This exposed the network to the full diversity of the dataset every epoch while properly balancing class gradients.

---

## Section III: Newly Completed Work & Scientific Experiments

### 1. Preprocessing Ablation Study (Task 2)
To scientifically evaluate whether multi-channel feature synthesis is beneficial compared to standard grayscale, we conducted a controlled ablation on `convnext_tiny` across identical participant splits:

| Experiment | Preprocessing Channel Representation | Val AUROC | Val PR-AUC | Val Accuracy | Sens @ 90% Spec | Val Brier |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **EXP_B (Winner)** | **Norm + CLAHE + High-Pass (Multi-Channel Domain)** | **0.6626** | **0.5903** | **60.78%** | **0.1762** | **0.2371** |
| EXP_A | Replicated Grayscale (3x Norm) | 0.6374 | 0.5871 | 45.26% | 0.2000 | 0.3382 |
| EXP_C | Norm + CLAHE (No High-Pass) | 0.6090 | 0.5353 | 52.37% | 0.1381 | 0.2505 |
| EXP_D | Norm + High-Pass (No CLAHE) | 0.5912 | 0.5222 | 54.74% | 0.1381 | 0.2729 |

* **Scientific Conclusion:** The multi-channel representation (Experiment B) achieved the highest AUROC ($0.6626$), highest PR-AUC ($0.5903$), and lowest Brier error ($0.2371$). Processing low-frequency background density, local glandular contrast (CLAHE), and high-frequency edge spiculation simultaneously grants deep backbones superior discriminative capability.
* Visual comparisons are documented in [preprocessing_ablation_samples.png](file:///C:/Users/anush/OneDrive/Desktop/mammoscan/outputs/plots/preprocessing_ablation_samples.png) and [preprocessing_ablation_comparison.png](file:///C:/Users/anush/OneDrive/Desktop/mammoscan/outputs/plots/preprocessing_ablation_comparison.png).

---

### 2. Controlled Training Improvements (Task 3)
We investigated and benchmarked training modifications on ConvNeXt-Tiny using validation data:

| Experiment Key | Methodological Variation | Val AUROC | Val PR-AUC | Val Accuracy | Sens @ 90% Spec | Val Brier |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **exp1_class_weighted_bce (Champion)** | **Class-Weighted BCE (`pos_weight=1.27`) + Full Shuffled Sampling** | **0.6862** | **0.6139** | **56.03%** | **0.1905** | **0.2328** |
| baseline_convnext | WeightedRandomSampler + Standard BCE (Stage 3 Baseline) | 0.6626 | 0.5903 | 60.78% | 0.1762 | 0.2371 |
| exp3_optimized_convnext | Tuned LR (1.5e-4 / 2e-3), wd 0.01, 7 epochs, Affine Aug | 0.5886 | 0.5577 | 54.74% | 0.1810 | 0.2758 |
| exp2_focal_loss | Focal Loss ($\gamma=2.0, \alpha=0.55$) | 0.5587 | 0.5098 | 45.26% | 0.1333 | 0.2635 |

* **Finding:** `exp1_class_weighted_bce` achieved superior discriminative performance, pushing Validation AUROC to **0.6862** and Validation PR-AUC to **0.6139**. Focal loss suffered on whole-mammogram classification due to small lesion area relative to background tissue.
* Results are archived in [training_improvements_results.csv](file:///C:/Users/anush/OneDrive/Desktop/mammoscan/outputs/experiments/training_improvements_results.csv) and [training_improvements_comparison.png](file:///C:/Users/anush/OneDrive/Desktop/mammoscan/outputs/plots/training_improvements_comparison.png).

---

### 3. Probability Calibration via Temperature Scaling (Task 5)
* **Optimization:** Learned a single positive temperature parameter $T$ on validation logits by minimizing negative log-likelihood (NLL):
  $$T^* = 1.3092$$
* **Impact on Reliability:**
  * Validation NLL reduced from $0.6540$ to **$0.6510$**.
  * Validation Brier score improved from $0.2328$ to **$0.2309$**.
  * Test Expected Calibration Error (ECE): **$6.28\%$** across 10 reliability bins.
* Calibration parameters and reliability curves are preserved in [calibration_results.json](file:///C:/Users/anush/OneDrive/Desktop/mammoscan/outputs/experiments/calibration_results.json) and [calibration_reliability_diagram.png](file:///C:/Users/anush/OneDrive/Desktop/mammoscan/outputs/plots/calibration_reliability_diagram.png).

---

### 4. Final Untouched Test Evaluation (Task 6)
Following model selection and pipeline freezing, the champion ConvNeXt-Tiny model was evaluated once on the untouched **464-image test cohort** (235 patients; 257 Benign, 207 Malignant) at the frozen operating threshold ($0.3810$) and frozen calibration temperature ($T = 1.3092$).

To account for inter-view correlation within patients, 95% Confidence Intervals were computed using **1,000 patient-level clustered bootstrap iterations**:

| Test Metric | Point Estimate | 95% Patient-Clustered Bootstrap CI |
| :--- | :---: | :---: |
| **AUROC** | **0.6398** | **[0.5823 — 0.7022]** |
| **PR-AUC** | **0.5949** | **[0.5121 — 0.6756]** |
| **Accuracy** | **60.34%** | **[55.50% — 65.47%]** |
| **Balanced Accuracy** | **60.25%** | **[55.36% — 65.57%]** |
| **Sensitivity (Recall)** | **59.42%** | **[51.82% — 66.67%]** |
| **Specificity** | **61.09%** | **[53.90% — 67.70%]** |
| **Precision (PPV)** | **55.16%** | **[47.11% — 63.09%]** |
| **F1-Score** | **0.5721** | **[0.5067 — 0.6328]** |
| **Calibrated Brier Score** | **0.2326** | **[0.2157 — 0.2550]** |
| **Expected Calibration Error** | **6.28%** | *(10-bin reliability partition)* |

#### Test Contingency Matrix (N = 464 images):
* **True Negatives (TN):** 157 (Correctly classified Benign)
* **False Positives (FP):** 100 (Benign flagged for recall)
* **False Negatives (FN):** 84 (Malignancies missed below threshold)
* **True Positives (TP):** 123 (Correctly identified Malignancies)

All test artifacts are saved in:
* [test_roc_curve.png](file:///C:/Users/anush/OneDrive/Desktop/mammoscan/outputs/plots/test_roc_curve.png)
* [test_precision_recall_curve.png](file:///C:/Users/anush/OneDrive/Desktop/mammoscan/outputs/plots/test_precision_recall_curve.png)
* [test_confusion_matrix.png](file:///C:/Users/anush/OneDrive/Desktop/mammoscan/outputs/plots/test_confusion_matrix.png)
* [test_calibration_plot.png](file:///C:/Users/anush/OneDrive/Desktop/mammoscan/outputs/plots/test_calibration_plot.png)
* [test_metrics.json](file:///C:/Users/anush/OneDrive/Desktop/mammoscan/outputs/reports/test_metrics.json)
* [final_test_report.txt](file:///C:/Users/anush/OneDrive/Desktop/mammoscan/outputs/reports/final_test_report.txt)

---

### 5. Grad-CAM Diagnostic Interpretability (Task 7)
Grad-CAM was implemented on the final $7 \times 7$ feature representations (`model.stages[3].blocks[-1]`) of ConvNeXt-Tiny. Heatmaps were extracted across the four outcome quartiles:
1. **True Positive (TP):** Attention sharply focused on spiculation margins and radiodense core mass.
2. **True Negative (TN):** Diffuse, low-intensity background activation without focal focal clustering.
3. **False Positive (FP):** High activation driven by dense fibroglandular parenchymal overlap mimicking a mass lesion.
4. **False Negative (FN):** Low-contrast architectural distortion or occult lesion in dense tissue that failed to elicit sufficient convolutional activation.

Generated explainability figures:
* [gradcam_clinical_overview.png](file:///C:/Users/anush/OneDrive/Desktop/mammoscan/outputs/heatmaps/gradcam_clinical_overview.png)
* [gradcam_findings_report.txt](file:///C:/Users/anush/OneDrive/Desktop/mammoscan/outputs/heatmaps/gradcam_findings_report.txt)
* Individual case plots: [gradcam_case_TP.png](file:///C:/Users/anush/OneDrive/Desktop/mammoscan/outputs/heatmaps/gradcam_case_TP.png), [gradcam_case_TN.png](file:///C:/Users/anush/OneDrive/Desktop/mammoscan/outputs/heatmaps/gradcam_case_TN.png), [gradcam_case_FP.png](file:///C:/Users/anush/OneDrive/Desktop/mammoscan/outputs/heatmaps/gradcam_case_FP.png), [gradcam_case_FN.png](file:///C:/Users/anush/OneDrive/Desktop/mammoscan/outputs/heatmaps/gradcam_case_FN.png).

---

### 6. Independent Breast Density Classification (Task 8)
* **Dataset Discovery:** 3,101 out of 3,103 full mammograms ($99.94\%$) contain valid BI-RADS breast density categories (1: Fatty, 2: Scattered, 3: Heterogeneous, 4: Extremely Dense). Exactly 2 unrecorded records (category 0) were excluded.
* **Architecture:** Dedicated ResNet-50 multi-class classifier with a 4-class head trained using class-weighted cross-entropy on identical patient-level splits.
* **Validation Performance:**
  * **Top-1 Accuracy:** **$63.58\%$**
  * **Balanced Accuracy:** **$65.53\%$**
  * **Macro F1-Score:** **$0.6362$**
* Deliverables: [density_model_best.pt](file:///C:/Users/anush/OneDrive/Desktop/mammoscan/outputs/checkpoints/density_model_best.pt), [breast_density_report.txt](file:///C:/Users/anush/OneDrive/Desktop/mammoscan/outputs/reports/breast_density_report.txt), [breast_density_confusion_matrix.png](file:///C:/Users/anush/OneDrive/Desktop/mammoscan/outputs/plots/breast_density_confusion_matrix.png).

---

### 7. Reusable Inference Pipeline (`predict.py`) (Task 9)
Developed a modular CLI inference tool [predict.py](file:///C:/Users/anush/OneDrive/Desktop/mammoscan/predict.py) that accepts an arbitrary mammography image and executes:
* Automated 1st–99th percentile windowing and Otsu breast ROI detection.
* Laterality standardization and 3-channel synthesis.
* Calibrated forward inference through the frozen champion checkpoint.
* Grad-CAM heatmap extraction and diagnostic overlay generation.
* Output of structured prediction JSON and diagnostic visual report.

---

## Section IV: Performance Benchmarks & Statistical Comparison Tables

### 1. Master Model Benchmark (Validation Cohort)

| Model Key | Backbone | Preprocessing | Loss & Sampling | Val AUROC | Val PR-AUC | Val Accuracy | Balanced Acc | Sens @ 90% Spec |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`exp1_class_weighted_bce` (Champion)** | **ConvNeXt-Tiny** | **3-Ch Domain** | **Class-Weighted BCE (`pos_weight=1.27`)** | **0.6862** | **0.6139** | **56.03%** | **64.30%** | **0.1905** |
| `convnext_tiny` (Baseline) | ConvNeXt-Tiny | 3-Ch Domain | WeightedRandomSampler + BCE | 0.6626 | 0.5903 | 60.78% | 60.52% | 0.1762 |
| `swin_tiny` | Swin-Tiny | 3-Ch Domain | WeightedRandomSampler + BCE | 0.6596 | 0.5834 | 62.07% | 61.85% | 0.1857 |
| `efficientnetv2_s` | EfficientNetV2-S | 3-Ch Domain | WeightedRandomSampler + BCE | 0.6332 | 0.5876 | 57.33% | 57.10% | 0.2000 |
| `resnet50` | ResNet-50 | 3-Ch Domain | WeightedRandomSampler + BCE | 0.5989 | 0.5067 | 52.59% | 52.40% | 0.0667 |
| `exp_a` (Grayscale Ablation) | ConvNeXt-Tiny | 3x Grayscale | WeightedRandomSampler + BCE | 0.6374 | 0.5871 | 45.26% | 51.20% | 0.2000 |
| `exp2_focal_loss` | ConvNeXt-Tiny | 3-Ch Domain | Focal Loss ($\gamma=2.0$) | 0.5587 | 0.5098 | 45.26% | 50.80% | 0.1333 |

---

## Section V: Unresolved Limitations & Clinical Research Roadmap

1. **Resolution vs. Micro-Lesion Trade-off:** Resizing full mammograms (typically $3000 \times 5000$ pixels) to $224 \times 224$ pixels facilitates global architectural pattern recognition on standard compute hardware, but inevitably attenuates individual microcalcification morphology ($< 0.5$ mm). Future iterations should incorporate a two-stage patch-aggregation or high-resolution zoom branch ($1024 \times 1024$).
2. **Multi-View Bilateral Fusion:** Current models evaluate individual 2D projections independently. In clinical radiology, radiologists simultaneously inspect CC and MLO views alongside the contralateral breast to identify asymmetric densities. A dual-view Siamese fusion backbone is recommended.
3. **Absence of Screening Normals in CBIS-DDSM:** CBIS-DDSM curates exclusively biopsied lesions (benign vs. malignant). Consequently, the negative class represents biopsy-proven benign lesions rather than healthy screening-negative mammograms. Validating on broader cohorts (such as VinDr-Mammo or EMBED) containing screening normals is critical before real-world screening triage.

---

## Section VI: Complete Inventory of Preserved, Modified, and Created Files

### 1. Preserved Existing Assets (Verified Unmodified)
* Original Dataset: `CBIS-DDSM-KAGGLE/csv/` (6 CSVs) and `CBIS-DDSM-KAGGLE/jpeg/` (10,237 JPEGs)
* Preprocessed Cache: `outputs/preprocessed/*.png` (3,103 cached 224x224 PNGs)
* Split Manifests: `outputs/splits/train.csv`, `outputs/splits/val.csv`, `outputs/splits/test.csv`
* Stage 1 Artifacts: `outputs/dataset_audit.txt`, `outputs/dataset_summary.json`, `outputs/plots/class_distribution.png`
* Stage 2 Artifacts: `outputs/preprocessing_report.txt`, `outputs/plots/sample_preprocessing.png`
* Stage 3 Baseline Checkpoints: `convnext_tiny_best.pt`, `swin_tiny_best.pt`, `efficientnetv2_s_best.pt`, `resnet50_best.pt`
* Stage 3 Reports: `outputs/model_comparison.csv`, `outputs/plots/model_comparison.png`, `outputs/plots/training_curves_all_models.png`

### 2. Newly Created Modules & Scripts
* `pipeline_integrity_check.py`: Comprehensive forensic integrity verification script.
* `preprocessing_ablation.py`: Controlled preprocessing ablation study module.
* `train_experiments.py`: Controlled training improvements and hyperparameter tuning module.
* `model_selection.py`: Validation model selection, threshold optimization, and pipeline freezing script.
* `calibration.py`: Temperature scaling and probability calibration module.
* `final_evaluation.py`: Unbiased test evaluation with patient-level bootstrap resampling.
* `explainability.py`: Grad-CAM explainability and clinical quartile heatmap generator.
* `density_experiment.py`: Independent 4-class breast density classification module.
* `predict.py`: Reusable inference CLI module.
* `README.md`: Project documentation.
* `MAMMOSCAN_FINAL_PROGRESS_REPORT.md`: This comprehensive master final report.

### 3. Newly Created Artifacts & Deliverables
* Checkpoints:
  * `outputs/checkpoints/mammoscan_selected_best.pt`: Official champion model checkpoint (ConvNeXt-Tiny Class-Weighted BCE).
  * `outputs/checkpoints/density_model_best.pt`: Dedicated 4-class ResNet-50 Breast Density model.
* Experiment Records:
  * `outputs/experiments/preprocessing_ablation_results.csv`
  * `outputs/experiments/preprocessing_ablation_config.json`
  * `outputs/experiments/training_improvements_results.csv`
  * `outputs/experiments/training_improvements_config.json`
  * `outputs/experiments/selected_model_config.json`
  * `outputs/experiments/calibration_results.json`
  * `outputs/experiments/val_logits_targets.npz`
* Evaluation & Forensic Reports:
  * `outputs/reports/pipeline_integrity_report.txt`
  * `outputs/reports/test_metrics.json`
  * `outputs/reports/final_test_report.txt`
  * `outputs/reports/breast_density_report.txt`
  * `outputs/heatmaps/gradcam_findings_report.txt`
* Diagnostic Plots & Heatmaps:
  * `outputs/plots/preprocessing_ablation_samples.png`
  * `outputs/plots/preprocessing_ablation_comparison.png`
  * `outputs/plots/training_improvements_comparison.png`
  * `outputs/plots/validation_operating_thresholds.png`
  * `outputs/plots/calibration_reliability_diagram.png`
  * `outputs/plots/test_roc_curve.png`
  * `outputs/plots/test_precision_recall_curve.png`
  * `outputs/plots/test_confusion_matrix.png`
  * `outputs/plots/test_calibration_plot.png`
  * `outputs/plots/breast_density_distribution.png`
  * `outputs/plots/breast_density_confusion_matrix.png`
  * `outputs/heatmaps/gradcam_case_TP.png`
  * `outputs/heatmaps/gradcam_case_TN.png`
  * `outputs/heatmaps/gradcam_case_FP.png`
  * `outputs/heatmaps/gradcam_case_FN.png`
  * `outputs/heatmaps/gradcam_clinical_overview.png`
  * `outputs/predictions/1-030_gradcam_report.png`
  * `outputs/predictions/1-030_prediction.json`

---

## Final Research Certification
The MammoScan AI project has fulfilled all requirements of the Master Specification. The pipeline maintains strict patient-level isolation, verified image-level ground truth mappings, calibrated probability outputs, reproducible experiment configurations, and transparent clinical explainability.
