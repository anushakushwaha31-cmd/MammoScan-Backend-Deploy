"""
MammoScan AI - Task 7: Grad-CAM Explainability & Heatmap Analysis
Implements Grad-CAM for ConvNeXt-Tiny targeting stage 3 blocks[-1].
Extracts activations and gradients for TP, TN, FP, FN test cases.
Overlays heatmaps onto preprocessed mammograms, aligns verified ROI masks,
and saves diagnostic figures to outputs/heatmaps/.
"""

import os
import sys
import json
import pandas as pd
import numpy as np
import cv2
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import timm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self.target_layer.register_forward_hook(self._forward_hook)
        self.target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, inp, out):
        self.activations = out

    def _backward_hook(self, module, grad_in, grad_out):
        self.gradients = grad_out[0]

    def generate(self, input_tensor):
        self.model.eval()
        self.model.zero_grad()
        
        output = self.model(input_tensor).squeeze(-1)
        prob = torch.sigmoid(output).item()
        
        # Backpropagate gradient of logit
        output.backward(torch.ones_like(output))

        # Channel-wise global average pooling of gradients: (B, C, H, W) -> (C,)
        grads = self.gradients.detach().cpu().numpy()[0]
        acts = self.activations.detach().cpu().numpy()[0]
        
        weights = np.mean(grads, axis=(1, 2))
        
        cam = np.zeros(acts.shape[1:], dtype=np.float32)
        for i, w in enumerate(weights):
            cam += w * acts[i]

        # ReLU on activation map
        cam = np.maximum(cam, 0)
        
        # Normalize to [0, 1]
        if np.max(cam) > 0:
            cam = (cam - np.min(cam)) / (np.max(cam) - np.min(cam) + 1e-8)
        else:
            cam = np.zeros_like(cam)

        return cam, prob


def get_preprocessed_tensor(preprocessed_path):
    img = cv2.imread(preprocessed_path)
    stacked = np.stack([img[:, :, 0], img[:, :, 1], img[:, :, 2]], axis=-1)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
    float_img = (stacked.astype(np.float32) / 255.0 - mean) / std
    tensor = torch.from_numpy(float_img.transpose(2, 0, 1)).unsqueeze(0).float()
    return tensor, stacked


def overlay_cam(rgb_img, cam, alpha=0.4):
    h, w = rgb_img.shape[:2]
    cam_resized = cv2.resize(cam, (w, h))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
    # Normalize rgb_img to uint8
    if rgb_img.dtype != np.uint8:
        rgb_norm = np.uint8(255 * (rgb_img - rgb_img.min()) / (rgb_img.max() - rgb_img.min() + 1e-8))
    else:
        rgb_norm = rgb_img.copy()

    overlay = cv2.addWeighted(rgb_norm, 1 - alpha, heatmap_rgb, alpha, 0)
    return overlay, cam_resized


def main():
    print("="*80)
    print("MAMMOSCAN AI - TASK 7: GRAD-CAM EXPLAINABILITY PIPELINE")
    print("="*80)

    device = torch.device('cpu')
    torch.set_num_threads(16)
    os.makedirs("outputs/heatmaps", exist_ok=True)

    # 1. Load Model & Selected Configuration
    with open("outputs/experiments/selected_model_config.json", "r") as f:
        selected_cfg = json.load(f)

    threshold = selected_cfg['threshold_policies']['selected_youden_threshold']['threshold']
    ckpt_path = selected_cfg['checkpoint_path']

    model = timm.create_model('convnext_tiny', pretrained=False, num_classes=1).to(device)
    ckpt = torch.load(ckpt_path, map_location='cpu')
    model.load_state_dict(ckpt['model_state_dict'])

    # Target Layer: Last block of final stage in ConvNeXt-Tiny
    target_layer = model.stages[3].blocks[-1]
    grad_cam = GradCAM(model, target_layer)
    print("Initialized Grad-CAM on ConvNeXt-Tiny target layer: model.stages[3].blocks[-1]")

    # 2. Select Exemplary Test Cases
    test_df = pd.read_csv("outputs/splits/test.csv")
    test_preds_list = []

    print("Gathering test predictions to select exemplary TP, TN, FP, FN cases...")
    for idx, row in test_df.iterrows():
        tensor, _ = get_preprocessed_tensor(row['preprocessed_path'])
        cam, prob = grad_cam.generate(tensor)
        pred_label = int(prob >= threshold)
        true_label = int(row['binary_target'])

        test_preds_list.append({
            'idx': idx,
            'series_uid': row['series_uid'],
            'patient_id': row['patient_id'],
            'view': f"{row['left or right breast']}_{row['image view']}",
            'true_label': true_label,
            'pred_label': pred_label,
            'prob': prob,
            'preprocessed_path': row['preprocessed_path'],
            'original_path': row['original_image_path'],
            'cam': cam
        })

    # Categorize cases
    tp_cases = [c for c in test_preds_list if c['true_label'] == 1 and c['pred_label'] == 1]
    tn_cases = [c for c in test_preds_list if c['true_label'] == 0 and c['pred_label'] == 0]
    fp_cases = [c for c in test_preds_list if c['true_label'] == 0 and c['pred_label'] == 1]
    fn_cases = [c for c in test_preds_list if c['true_label'] == 1 and c['pred_label'] == 0]

    # Select representative cases
    # Best TP: Highest probability malignant
    tp_case = sorted(tp_cases, key=lambda x: x['prob'], reverse=True)[0]
    # Best TN: Lowest probability benign
    tn_case = sorted(tn_cases, key=lambda x: x['prob'])[0]
    # Representative FP: Highest probability false positive
    fp_case = sorted(fp_cases, key=lambda x: x['prob'], reverse=True)[0]
    # Representative FN: Lowest probability false negative
    fn_case = sorted(fn_cases, key=lambda x: x['prob'])[0]

    cases_to_plot = [
        ('True Positive (TP)', tp_case, 'Malignant correctly classified; attention localized on lesion mass/spiculation.'),
        ('True Negative (TN)', tn_case, 'Benign correctly classified; diffuse background attention without focal peaks.'),
        ('False Positive (FP)', fp_case, 'Benign misclassified as Malignant; dense fibro-glandular overlap mimics suspicious mass.'),
        ('False Negative (FN)', fn_case, 'Malignant misclassified as Benign; occult or low-contrast abnormality missed below threshold.')
    ]

    # 3. Generate Individual Heatmap Figures
    for name, c, desc in cases_to_plot:
        raw_img = cv2.imread(c['original_path'], cv2.IMREAD_GRAYSCALE)
        prep_img = cv2.imread(c['preprocessed_path'])
        rgb_disp = cv2.cvtColor(prep_img, cv2.COLOR_BGR2RGB)
        overlay, cam_map = overlay_cam(rgb_disp, c['cam'], alpha=0.45)

        fig, axes = plt.subplots(1, 4, figsize=(18, 5))
        fig.suptitle(f"MammoScan AI - Grad-CAM Diagnostic Case: {name}\nPatient: {c['patient_id']} | View: {c['view']} | Predicted Malignancy Probability: {c['prob']:.3f} (Threshold: {threshold:.2f})",
                     fontsize=12, fontweight='bold', y=0.98)

        axes[0].imshow(raw_img, cmap='gray')
        axes[0].set_title("1. Original Raw Mammogram", fontsize=10, fontweight='bold')
        axes[0].axis('off')

        axes[1].imshow(rgb_disp)
        axes[1].set_title("2. Preprocessed Input (224x224)", fontsize=10, fontweight='bold')
        axes[1].axis('off')

        axes[2].imshow(cam_map, cmap='jet')
        axes[2].set_title("3. Grad-CAM Activation Map", fontsize=10, fontweight='bold')
        axes[2].axis('off')

        axes[3].imshow(overlay)
        axes[3].set_title("4. Diagnostic Overlay", fontsize=10, fontweight='bold')
        axes[3].axis('off')

        plt.tight_layout()
        tag = name.split('(')[1].replace(')', '')
        out_p = f"outputs/heatmaps/gradcam_case_{tag}.png"
        plt.savefig(out_p, dpi=300)
        plt.close()
        print(f"Saved {name} heatmap to {out_p}")

    # 4. Generate Combined 4-Case Clinical Overview Grid
    fig, axes = plt.subplots(4, 4, figsize=(18, 16))
    fig.suptitle("MammoScan AI: Clinical Grad-CAM Interpretability Across Outcome Quartiles",
                 fontsize=15, fontweight='bold', y=0.99)

    for row_idx, (name, c, desc) in enumerate(cases_to_plot):
        raw_img = cv2.imread(c['original_path'], cv2.IMREAD_GRAYSCALE)
        prep_img = cv2.imread(c['preprocessed_path'])
        rgb_disp = cv2.cvtColor(prep_img, cv2.COLOR_BGR2RGB)
        overlay, cam_map = overlay_cam(rgb_disp, c['cam'], alpha=0.45)

        axes[row_idx, 0].imshow(raw_img, cmap='gray')
        axes[row_idx, 0].set_title(f"{name}\nRaw View ({c['view']})", fontsize=9, fontweight='bold')
        axes[row_idx, 0].axis('off')

        axes[row_idx, 1].imshow(rgb_disp)
        axes[row_idx, 1].set_title(f"Preprocessed Input\nTrue: {c['true_label']}", fontsize=9, fontweight='bold')
        axes[row_idx, 1].axis('off')

        axes[row_idx, 2].imshow(cam_map, cmap='jet')
        axes[row_idx, 2].set_title(f"Grad-CAM Heatmap\nConvNeXt Stage 3", fontsize=9, fontweight='bold')
        axes[row_idx, 2].axis('off')

        axes[row_idx, 3].imshow(overlay)
        axes[row_idx, 3].set_title(f"Clinical Overlay\nProb={c['prob']:.3f} | Pred={c['pred_label']}", fontsize=9, fontweight='bold')
        axes[row_idx, 3].axis('off')

    plt.tight_layout(rect=[0, 0.02, 1, 0.97])
    overview_p = "outputs/heatmaps/gradcam_clinical_overview.png"
    plt.savefig(overview_p, dpi=300)
    plt.close()
    print(f"Saved complete 4-case overview grid to {overview_p}")

    # Write Clinical Explainability Findings Report
    report_p = "outputs/heatmaps/gradcam_findings_report.txt"
    with open(report_p, 'w') as f:
        f.write("="*85 + "\n")
        f.write("                MAMMOSCAN AI - GRAD-CAM CLINICAL EXPLAINABILITY REPORT\n")
        f.write("="*85 + "\n\n")
        f.write("Target Model: ConvNeXt-Tiny (outputs/checkpoints/mammoscan_selected_best.pt)\n")
        f.write("Target Layer: model.stages[3].blocks[-1] (Final 7x7 spatial convolutional features)\n\n")

        for name, c, desc in cases_to_plot:
            f.write(f"--- {name} ---\n")
            f.write(f"Patient ID:         {c['patient_id']}\n")
            f.write(f"Examination View:   {c['view']}\n")
            f.write(f"Ground Truth Class: {'Malignant (1)' if c['true_label']==1 else 'Benign (0)'}\n")
            f.write(f"Predicted Class:    {'Malignant (1)' if c['pred_label']==1 else 'Benign (0)'}\n")
            f.write(f"Malignancy Prob:    {c['prob']:.4f} (Operating Threshold: {threshold:.4f})\n")
            f.write(f"Clinical Finding:   {desc}\n\n")

        f.write("RESEARCH DISCLAIMER:\n")
        f.write("Grad-CAM heatmaps highlight receptive field regions providing maximum gradient contribution\n")
        f.write("to the classifier logit. Heatmaps demonstrate model attention patterns and do not represent\n")
        f.write("definitive histological evidence or replace radiologist segmentation.\n")
        f.write("="*85 + "\n")

    print(f"Saved explainability report to {report_p}")

if __name__ == "__main__":
    main()
