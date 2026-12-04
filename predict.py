"""
MammoScan AI - Task 9: Reusable Inference & Prediction Pipeline
Author: Senior Medical Imaging ML Engineer
Performs end-to-end preprocessing, calibrated inference, and Grad-CAM explainability on arbitrary mammograms.

Usage:
  python predict.py --image <path_to_mammogram.jpg> [--output_dir outputs/predictions] [--no_gradcam]
"""

import os
import sys
import argparse
import json
import numpy as np
import cv2
import torch
import torch.nn as nn
import timm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DISCLAIMER = (
    "RESEARCH PROTOTYPE DISCLAIMER: MammoScan AI is an investigative machine learning research "
    "prototype. It is NOT an FDA-cleared, CE-marked medical device or clinical diagnostic tool. "
    "Predicted malignancy probabilities reflect experimental feature correlations on CBIS-DDSM "
    "and must NOT be used for direct clinical management, biopsy deferral, or diagnosis. "
    "Always consult a licensed radiologist or oncologist."
)

class InferencePipeline:
    def __init__(self, config_path="outputs/experiments/selected_model_config.json", calib_path="outputs/experiments/calibration_results.json"):
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Configuration file {config_path} not found.")

        with open(config_path, 'r') as f:
            self.config = json.load(f)

        self.threshold = float(self.config['threshold_policies']['selected_youden_threshold']['threshold'])
        self.model_name = self.config['model_name']
        self.timm_backbone = self.config['timm_backbone']
        self.checkpoint_path = self.config['checkpoint_path']

        # Load Temperature Parameter
        if os.path.exists(calib_path):
            with open(calib_path, 'r') as f:
                calib_data = json.load(f)
            self.temperature = float(calib_data.get('optimal_temperature_T', 1.0))
        else:
            self.temperature = 1.0

        # Mean & Std for ImageNet normalization
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

        # Load PyTorch Model
        self.device = torch.device('cpu')
        torch.set_num_threads(min(16, os.cpu_count() or 4))
        self.model = timm.create_model(self.timm_backbone, pretrained=False, num_classes=1).to(self.device)
        ckpt = torch.load(self.checkpoint_path, map_location='cpu')
        self.model.load_state_dict(ckpt['model_state_dict'])
        self.model.eval()

        # Target layer for Grad-CAM
        self.target_layer = self.model.stages[3].blocks[-1]
        self._gradcam_acts = None
        self._gradcam_grads = None
        self.target_layer.register_forward_hook(self._cam_forward_hook)
        self.target_layer.register_full_backward_hook(self._cam_backward_hook)

    def _cam_forward_hook(self, module, inp, out):
        self._gradcam_acts = out

    def _cam_backward_hook(self, module, grad_in, grad_out):
        self._gradcam_grads = grad_out[0]

    def preprocess_image(self, input_path):
        """
        Executes verified Step 1 preprocessing pipeline:
          1. 1st-99th percentile windowing
          2. Otsu thresholding + largest connected component ROI crop
          3. Laterality normalization (chest wall on left)
          4. 3-Channel domain synthesis: Ch1=Norm, Ch2=CLAHE, Ch3=HighPass
          5. Resize to 224x224 and ImageNet normalization
        """
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Input image not found: {input_path}")

        img = cv2.imread(input_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"Could not decode image at {input_path}. Ensure it is a valid JPEG/PNG.")

        # 1. Percentile windowing
        p1, p99 = np.percentile(img, 1), np.percentile(img, 99)
        if p99 > p1:
            img_clipped = np.clip(img, p1, p99)
            norm = ((img_clipped - p1) / (p99 - p1) * 255.0).astype(np.uint8)
        else:
            norm = img.astype(np.uint8)

        # 2. Otsu thresholding & largest connected component
        h_orig, w_orig = norm.shape
        scale_factor = 4
        norm_small = cv2.resize(norm, (w_orig // scale_factor, h_orig // scale_factor), interpolation=cv2.INTER_AREA)
        _, thresh_small = cv2.threshold(norm_small, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        thresh_small = cv2.morphologyEx(thresh_small, cv2.MORPH_CLOSE, kernel)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(thresh_small)
        if num_labels > 1:
            largest_idx = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
            xs, ys, ws, hs = stats[largest_idx, cv2.CC_STAT_LEFT:cv2.CC_STAT_LEFT+4]
            margin = 20
            x1 = max(0, int(xs * scale_factor) - margin)
            y1 = max(0, int(ys * scale_factor) - margin)
            x2 = min(w_orig, int((xs + ws) * scale_factor) + margin)
            y2 = min(h_orig, int((ys + hs) * scale_factor) + margin)
            cropped = norm[y1:y2, x1:x2]
        else:
            cropped = norm

        # 3. Standardize laterality: ensure chest wall on left
        h_c, w_c = cropped.shape
        left_mass = np.sum(cropped[:, :w_c//2])
        right_mass = np.sum(cropped[:, w_c//2:])
        if right_mass > left_mass:
            cropped = cv2.flip(cropped, 1)

        # 4. Synthesize 3 Channels
        ch1 = cv2.resize(cropped, (224, 224), interpolation=cv2.INTER_AREA)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        ch2 = clahe.apply(ch1)
        blurred = cv2.GaussianBlur(ch1, (0, 0), sigmaX=3.0)
        high_pass = cv2.subtract(ch1, blurred)
        ch3 = cv2.normalize(high_pass, None, 0, 255, cv2.NORM_MINMAX)

        stacked = np.stack([ch1, ch2, ch3], axis=-1)
        float_img = (stacked.astype(np.float32) / 255.0 - self.mean) / self.std
        tensor = torch.from_numpy(float_img.transpose(2, 0, 1)).unsqueeze(0).float()
        return tensor, stacked, img

    def predict(self, input_path, generate_cam=True):
        tensor, preprocessed_rgb, raw_img = self.preprocess_image(input_path)
        tensor = tensor.to(self.device)

        self.model.zero_grad()
        output = self.model(tensor).squeeze(-1)
        raw_prob = float(torch.sigmoid(output).item())
        calib_prob = float(torch.sigmoid(output / self.temperature).item())
        predicted_class = "MALIGNANT" if raw_prob >= self.threshold else "BENIGN"

        cam_overlay = None
        if generate_cam:
            output.backward(torch.ones_like(output))
            grads = self._gradcam_grads.detach().cpu().numpy()[0]
            acts = self._gradcam_acts.detach().cpu().numpy()[0]
            weights = np.mean(grads, axis=(1, 2))
            cam = np.zeros(acts.shape[1:], dtype=np.float32)
            for i, w in enumerate(weights):
                cam += w * acts[i]
            cam = np.maximum(cam, 0)
            if np.max(cam) > 0:
                cam = (cam - np.min(cam)) / (np.max(cam) - np.min(cam) + 1e-8)
            else:
                cam = np.zeros_like(cam)

            cam_resized = cv2.resize(cam, (224, 224))
            heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
            heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
            cam_overlay = cv2.addWeighted(preprocessed_rgb, 0.55, heatmap_rgb, 0.45, 0)

        results = {
            'input_image': os.path.abspath(input_path),
            'model_architecture': f"{self.model_name} ({self.timm_backbone})",
            'checkpoint': self.checkpoint_path,
            'predicted_class': predicted_class,
            'raw_malignancy_probability': round(raw_prob, 4),
            'calibrated_malignancy_probability': round(calib_prob, 4),
            'operating_threshold': round(self.threshold, 4),
            'calibration_temperature': round(self.temperature, 4),
            'disclaimer': DISCLAIMER
        }

        return results, raw_img, preprocessed_rgb, cam_overlay


def main():
    parser = argparse.ArgumentParser(description="MammoScan AI - Inference & Explainability Pipeline")
    parser.add_argument("--image", type=str, required=True, help="Path to mammogram JPEG/PNG image")
    parser.add_argument("--output_dir", type=str, default="outputs/predictions", help="Directory to save outputs")
    parser.add_argument("--no_gradcam", action="store_true", help="Disable Grad-CAM generation")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    pipeline = InferencePipeline()

    print("\n" + "="*80)
    print("MAMMOSCAN AI - RADIOLOGICAL PREDICTION & EXPLAINABILITY SYSTEM")
    print("="*80)

    try:
        results, raw_img, prep_img, cam_overlay = pipeline.predict(args.image, generate_cam=not args.no_gradcam)
    except Exception as e:
        print(f"ERROR: Inference failed - {e}")
        sys.exit(1)

    base_name = os.path.splitext(os.path.basename(args.image))[0]
    json_path = os.path.join(args.output_dir, f"{base_name}_prediction.json")
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=4)

    if cam_overlay is not None:
        plot_path = os.path.join(args.output_dir, f"{base_name}_gradcam_report.png")
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(raw_img, cmap='gray')
        axes[0].set_title(f"1. Raw Mammogram\n{raw_img.shape[1]}x{raw_img.shape[0]} px", fontsize=10, fontweight='bold')
        axes[0].axis('off')

        axes[1].imshow(prep_img)
        axes[1].set_title("2. Preprocessed (3-Channel)\n224x224 px", fontsize=10, fontweight='bold')
        axes[1].axis('off')

        axes[2].imshow(cam_overlay)
        axes[2].set_title(f"3. Grad-CAM Overlay\nPred: {results['predicted_class']} (Prob: {results['calibrated_malignancy_probability']:.2f})", fontsize=10, fontweight='bold')
        axes[2].axis('off')

        plt.suptitle(f"MammoScan AI Prediction: {base_name} | {results['predicted_class']} (Prob: {results['calibrated_malignancy_probability']:.3f})", 
                     fontsize=12, fontweight='bold')
        plt.tight_layout()
        plt.savefig(plot_path, dpi=300)
        plt.close()
        print(f"Saved Grad-CAM visualization to: {plot_path}")

    print("\nDIAGNOSTIC SUMMARY:")
    print(f"  Input Image:             {results['input_image']}")
    print(f"  Model Architecture:      {results['model_architecture']}")
    print(f"  Operating Threshold:     {results['operating_threshold']}")
    print(f"  Raw Probability:         {results['raw_malignancy_probability']:.4f}")
    print(f"  Calibrated Probability:  {results['calibrated_malignancy_probability']:.4f}")
    print(f"  Predicted Classification:{results['predicted_class']:^12}")
    print(f"  Prediction JSON:         {json_path}")
    print("\n" + "-"*80)
    print(results['disclaimer'])
    print("-"*80 + "\n")

if __name__ == "__main__":
    main()
