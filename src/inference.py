"""
MammoScan AI — Inference Module
Adapted from predict.py for use as a reusable Flask application module.
Implements the EXACT same preprocessing pipeline used during model training.
"""

import os
import io
import gc
import json
import base64
import numpy as np
import cv2
import torch
import timm
from PIL import Image

# Project root is one directory above src/
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DISCLAIMER = (
    "MammoScan AI is an experimental research prototype. It is NOT a medical "
    "device and must not be used to diagnose, rule out, or make treatment "
    "decisions about breast cancer. Consult a qualified radiologist or "
    "healthcare professional."
)


class InferencePipeline:
    """
    Reusable inference pipeline for MammoScan AI.
    Loads the selected ConvNeXt-Tiny champion model at construction time
    and provides single-image (with Grad-CAM) and batch inference methods.
    """

    def __init__(self, config_path: str = None, calib_path: str = None):
        impr_config = os.path.join(
            BASE_DIR, "outputs", "improvement", "final_model_config.json"
        )
        if config_path is None:
            if os.path.exists(impr_config):
                config_path = impr_config
            else:
                config_path = os.path.join(
                    BASE_DIR, "outputs", "experiments", "selected_model_config.json"
                )
        if calib_path is None:
            calib_path = os.path.join(
                BASE_DIR, "outputs", "experiments", "calibration_results.json"
            )

        # --- Load model configuration ---
        with open(config_path, "r", encoding="utf-8-sig") as f:
            self.config = json.load(f)

        self.timm_backbone = self.config["timm_backbone"]
        self.input_type    = self.config.get("input_type", "full_mammogram")
        self.model_version = self.config.get("source_experiment", "ExpA_convnext_roi224")
        self.preprocessing_version = (
            "roi_crop_3ch_clahe_hp_224_v2"
            if self.input_type == "roi_crop"
            else "full_mammo_otsu_3ch_224_v1"
        )
        raw_name           = self.config["model_name"]
        if raw_name == "convnext_tiny":
            self.model_name = "ConvNeXt-Tiny (ROI Crop 224×224)" if self.input_type == "roi_crop" else "ConvNeXt-Tiny"
        else:
            self.model_name = raw_name

        # Resolve checkpoint path relative to project root
        ckpt_rel = self.config["checkpoint_path"]
        self.checkpoint_path = (
            ckpt_rel if os.path.isabs(ckpt_rel)
            else os.path.join(BASE_DIR, ckpt_rel)
        )

        # Validation-selected threshold (Youden's J, never re-tuned on test set)
        if "threshold" in self.config:
            self.threshold = float(self.config["threshold"])
        else:
            self.threshold = float(
                self.config["threshold_policies"]["selected_youden_threshold"]["threshold"]
            )

        # --- Calibration ---
        if "temperature" in self.config:
            self.temperature = float(self.config["temperature"])
            self.calibrated  = True
        else:
            self.temperature  = 1.0
            self.calibrated   = False
            if os.path.exists(calib_path):
                with open(calib_path, "r", encoding="utf-8-sig") as f:
                    calib = json.load(f)
                self.temperature = float(calib.get("optimal_temperature_T", 1.0))
                self.calibrated  = True

        # --- ImageNet normalisation constants ---
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
        self.std  = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

        # --- CPU device ---
        self.device = torch.device("cpu")
        default_threads = min(4, os.cpu_count() or 2)
        num_threads = int(os.environ.get("MAMMOSCAN_TORCH_THREADS", str(default_threads)))
        torch.set_num_threads(max(1, num_threads))

        # --- Load model (mmap avoids loading unused optimizer_state_dict into RAM) ---
        self.model = timm.create_model(self.timm_backbone, pretrained=False, num_classes=1)
        try:
            ckpt = torch.load(
                self.checkpoint_path, map_location="cpu", weights_only=False, mmap=True
            )
        except TypeError:
            ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        del ckpt
        gc.collect()
        self.model.to(self.device)
        self.model.eval()

        # Check if model cleanly supports single-pass backbone + head-only Grad-CAM
        self._has_split_head = (
            hasattr(self.model, "forward_features")
            and hasattr(self.model, "forward_head")
            and isinstance(getattr(self.model, "norm_pre", None), torch.nn.Identity)
        )
        if self._has_split_head:
            for p in self.model.parameters():
                p.requires_grad_(False)

        # --- Grad-CAM hooks (ConvNeXt-Tiny: stage 3, last block) ---
        self.target_layer = self.model.stages[3].blocks[-1]
        self._cam_acts    = None
        self._cam_grads   = None
        self._fwd_hook_handle = None
        self._bwd_hook_handle = None
        if not self._has_split_head:
            self._fwd_hook_handle = self.target_layer.register_forward_hook(self._fwd_hook)
            self._bwd_hook_handle = self.target_layer.register_full_backward_hook(self._bwd_hook)

        print(f"[InferencePipeline] Loaded   : {self.model_name}")
        print(f"[InferencePipeline] Checkpoint: {self.checkpoint_path}")
        print(f"[InferencePipeline] Threshold : {self.threshold:.4f}")
        print(f"[InferencePipeline] Temperature (T): {self.temperature:.4f}")

    # ------------------------------------------------------------------ hooks
    def _fwd_hook(self, module, inp, out):
        self._cam_acts = out

    def _bwd_hook(self, module, grad_in, grad_out):
        self._cam_grads = grad_out[0]

    # ------------------------------------------------------------ preprocessing
    def preprocess_image(self, img_path: str, image_mode: str = "auto"):
        """
        Apply the preprocessing pipeline matching training:
          - ROI crops: 1st–99th-percentile windowing -> 224x224 -> 3-ch (Norm | CLAHE | High-Pass) -> ImageNet norm.
          - Full mammograms: Otsu breast-region crop + laterality flip fallback, with explicit domain-gap warning.

        Returns
        -------
        tensor             : (1, 3, 224, 224) float32 Torch tensor
        prep_rgb_u8        : (224, 224, 3) uint8 numpy array
        raw_gray           : original grayscale image
        detected_type      : 'roi_crop' or 'full_mammogram'
        image_type_warning : str or None
        """
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"Cannot decode image: {img_path}")
        raw_gray = img.copy()

        # 1. Percentile windowing
        p1, p99 = np.percentile(img, 1), np.percentile(img, 99)
        if p99 > p1:
            img_clip = np.clip(img, p1, p99)
            norm = ((img_clip - p1) / (p99 - p1) * 255.0).astype(np.uint8)
        else:
            norm = img.astype(np.uint8)

        # 2. Detect full mammogram vs ROI crop
        h, w = norm.shape
        dark_frac = float(np.mean(img < 15))
        is_full_heuristic = (dark_frac > 0.35) or ((max(h, w) > 1200) and (dark_frac > 0.20))
        is_full = (image_mode == "full_mammogram") or (image_mode == "auto" and is_full_heuristic)

        image_type_warning = None
        if is_full:
            detected_type = "full_mammogram"
            if self.input_type == "roi_crop":
                image_type_warning = (
                    "Full breast mammogram detected. The active model was trained on "
                    "lesion-centered ROI crops, not uncropped full mammograms. "
                    "Automatic breast-region framing was applied as a fallback, which cannot "
                    "isolate individual lesions. Please upload a lesion-centered ROI crop "
                    "for reliable lesion evaluation."
                )
        else:
            detected_type = "roi_crop"

        do_otsu = is_full or (self.input_type != "roi_crop")
        crop_box = (0, 0, w, h)
        flipped = False
        if do_otsu:
            sf   = 4
            small = cv2.resize(norm, (max(1, w // sf), max(1, h // sf)), interpolation=cv2.INTER_AREA)
            _, thresh = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            kern  = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
            thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kern)
            n, _, stats, _ = cv2.connectedComponentsWithStats(thresh)
            if n > 1:
                idx = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
                xs, ys, ws, hs = stats[idx, cv2.CC_STAT_LEFT:cv2.CC_STAT_LEFT + 4]
                m  = max(4, min(20, int(0.03 * max(h, w))))
                x1 = max(0, int(xs * sf) - m)
                y1 = max(0, int(ys * sf) - m)
                x2 = min(w, int((xs + ws) * sf) + m)
                y2 = min(h, int((ys + hs) * sf) + m)
                cropped = norm[y1:y2, x1:x2]
                crop_box = (x1, y1, x2, y2)
            else:
                cropped = norm

            # 3. Laterality normalisation (chest wall on left)
            hc, wc = cropped.shape
            if np.sum(cropped[:, wc // 2:]) > np.sum(cropped[:, :wc // 2]):
                cropped = cv2.flip(cropped, 1)
                flipped = True
        else:
            cropped = norm

        self._last_alignment = {
            "orig_shape": (h, w),
            "crop_box": crop_box,
            "flipped": flipped,
        }

        # 4. 3-channel synthesis
        ch1   = cv2.resize(cropped, (224, 224), interpolation=cv2.INTER_AREA)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        ch2   = clahe.apply(ch1)
        blur  = cv2.GaussianBlur(ch1, (0, 0), sigmaX=3.0)
        hp    = cv2.subtract(ch1, blur)
        ch3   = cv2.normalize(hp, None, 0, 255, cv2.NORM_MINMAX)

        stacked = np.stack([ch1, ch2, ch3], axis=-1)   # H×W×3 uint8

        # 5. ImageNet normalisation → tensor
        float_img = (stacked.astype(np.float32) / 255.0 - self.mean) / self.std
        tensor    = torch.from_numpy(float_img.transpose(2, 0, 1)).unsqueeze(0).float()

        return tensor, stacked, raw_gray, detected_type, image_type_warning

    def load_preprocessed_tensor(self, prep_path: str):
        """
        Load an already-cached preprocessed image (outputs/preprocessed/*.png).
        Apply only ImageNet normalisation. No breast-ROI recomputation.
        """
        img = cv2.imread(str(prep_path))          # BGR uint8
        if img is None:
            raise ValueError(f"Cannot load preprocessed image: {prep_path}")
        rgb       = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        normed    = (rgb - self.mean) / self.std
        tensor    = torch.from_numpy(normed.transpose(2, 0, 1)).unsqueeze(0).float()
        return tensor

    # ------------------------------------------------------------ Grad-CAM
    def _build_gradcam_overlay(self, raw_gray: np.ndarray, alignment: dict = None) -> np.ndarray | None:
        """
        Compute Grad-CAM heatmap aligned to the original mammogram image.
        Reverses any fallback breast-region crop or horizontal laterality flip
        so the heatmap sits accurately on the uploaded image.
        """
        if self._cam_acts is None or self._cam_grads is None or raw_gray is None:
            return None
        try:
            grads = self._cam_grads.detach().cpu().numpy()[0]   # C×h×w
            acts  = self._cam_acts.detach().cpu().numpy()[0]    # C×h×w
            weights = np.mean(grads, axis=(1, 2))
            cam = np.sum(weights[:, None, None] * acts, axis=0).astype(np.float32)
            cam = np.maximum(cam, 0.0)
            cam_max = float(np.max(cam))
            if cam_max > 0.0:
                cam_min = float(np.min(cam))
                cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)
            else:
                return None

            h_orig, w_orig = raw_gray.shape[:2]
            if alignment is not None:
                x1, y1, x2, y2 = alignment.get("crop_box", (0, 0, w_orig, h_orig))
                flipped = bool(alignment.get("flipped", False))
            else:
                x1, y1, x2, y2 = 0, 0, w_orig, h_orig
                flipped = False

            box_w = max(1, x2 - x1)
            box_h = max(1, y2 - y1)
            cam_box = cv2.resize(cam, (box_w, box_h), interpolation=cv2.INTER_CUBIC)
            cam_box = np.clip(cam_box, 0.0, 1.0)
            if flipped:
                cam_box = cv2.flip(cam_box, 1)

            cam_full = np.zeros((h_orig, w_orig), dtype=np.float32)
            cam_full[y1:y2, x1:x2] = cam_box

            base_rgb = cv2.cvtColor(raw_gray, cv2.COLOR_GRAY2RGB)
            max_side = max(h_orig, w_orig)
            if max_side > 1200:
                scale = 1200.0 / float(max_side)
                new_w = max(1, int(round(w_orig * scale)))
                new_h = max(1, int(round(h_orig * scale)))
                base_rgb = cv2.resize(base_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
                cam_full = cv2.resize(cam_full, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

            heatmap = cv2.applyColorMap(np.uint8(255.0 * np.clip(cam_full, 0.0, 1.0)), cv2.COLORMAP_JET)
            hmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
            overlay = cv2.addWeighted(base_rgb, 0.60, hmap_rgb, 0.40, 0)
            return overlay
        except Exception:
            return None

    # ---------------------------------------------------- single-image predict
    def predict_single(self, img_path: str, generate_cam: bool = True, image_mode: str = "auto"):
        """
        Run inference on a single uploaded image.
        Grad-CAM targets the malignant class (single-logit positive output, class=1)
        and is generated ONLY when predicted_class == 'MALIGNANT'.

        Returns
        -------
        result_dict  : prediction metadata
        raw_gray     : (H, W) uint8 — original image
        prep_rgb_u8  : (224, 224, 3) uint8 — preprocessed
        cam_overlay  : (H', W', 3) uint8 or None — malignant-focused Grad-CAM overlay
        """
        self._last_alignment = None
        tensor, prep_rgb, raw_gray, detected_type, image_type_warning = self.preprocess_image(
            img_path, image_mode=image_mode
        )
        alignment = self._last_alignment
        tensor = tensor.to(self.device)

        self._cam_acts = None
        self._cam_grads = None
        feats = None

        with torch.inference_mode():
            if self._has_split_head:
                feats = self.model.forward_features(tensor)
                output = self.model.forward_head(feats).squeeze(-1)
            else:
                output = self.model(tensor).squeeze(-1)
            raw_logit = float(output.item())
            raw_prob = float(torch.sigmoid(output).item())

        # Calibrated probability (temperature scaling)
        eps = 1e-7
        logit = np.log(np.clip(raw_prob, eps, 1 - eps) / (1 - np.clip(raw_prob, eps, 1 - eps)))
        calib_p = float(1.0 / (1.0 + np.exp(-logit / self.temperature)))

        # Unrounded probability compared against validated threshold
        pred_class = "MALIGNANT" if raw_prob >= self.threshold else "BENIGN"

        # Generate malignant-focused Grad-CAM ONLY for MALIGNANT predictions
        cam_overlay = None
        if generate_cam and pred_class == "MALIGNANT":
            try:
                self._cam_acts = None
                self._cam_grads = None
                if self._has_split_head and feats is not None:
                    # Head-only gradient (MUST run outside torch.inference_mode)
                    feats_req = feats.detach().clone().requires_grad_(True)
                    grad_out = self.model.forward_head(feats_req)
                    malignant_score = grad_out[:, 0].sum() if grad_out.ndim > 1 else grad_out.sum()
                    grads_feats = torch.autograd.grad(malignant_score, feats_req)[0]
                    self._cam_acts = feats_req.detach()
                    self._cam_grads = grads_feats.detach()
                    del grad_out, malignant_score, feats_req, grads_feats
                else:
                    self.model.zero_grad(set_to_none=True)
                    grad_out = self.model(tensor)
                    # Target the malignant class logit (single-logit BCEWithLogits model: index 0 -> P(Malignant))
                    malignant_score = grad_out[:, 0].sum() if grad_out.ndim > 1 else grad_out.sum()
                    malignant_score.backward()
                cam_overlay = self._build_gradcam_overlay(raw_gray, alignment=alignment)
            except Exception:
                cam_overlay = None
            finally:
                self._cam_acts = None
                self._cam_grads = None
                self.model.zero_grad(set_to_none=True)

        del tensor, feats

        result_dict = {
            "predicted_class":                  pred_class,
            "raw_logit":                        round(raw_logit, 4),
            "raw_malignancy_probability":       raw_prob,
            "calibrated_malignancy_probability":calib_p,
            "operating_threshold":              float(self.threshold),
            "calibration_temperature":          float(self.temperature),
            "model_architecture":               f"{self.model_name} ({self.timm_backbone})",
            "model_name":                       self.model_name,
            "model_version":                    self.model_version,
            "preprocessing_version":            self.preprocessing_version,
            "image_type":                       detected_type,
            "image_type_warning":               image_type_warning,
            "calibration_applied":              self.calibrated,
            "disclaimer":                       DISCLAIMER,
        }
        return result_dict, raw_gray, prep_rgb, cam_overlay

    # ---------------------------------------------------- batch inference
    def predict_batch_from_preprocessed(self, prep_paths: list, batch_size: int = 16) -> list:
        """
        Batch inference using cached preprocessed images.
        Returns list of raw sigmoid probabilities (no calibration applied here).
        """
        all_probs = []
        n = len(prep_paths)
        with torch.no_grad():
            for start in range(0, n, batch_size):
                batch_paths = prep_paths[start:start + batch_size]
                tensors     = []
                for p in batch_paths:
                    try:
                        tensors.append(self.load_preprocessed_tensor(p))
                    except Exception as e:
                        print(f"  [WARN] Cannot load {p}: {e} — using zeros")
                        tensors.append(torch.zeros(1, 3, 224, 224))

                batch   = torch.cat(tensors, dim=0).to(self.device)
                outputs = self.model(batch).squeeze(-1)
                probs   = torch.sigmoid(outputs).cpu().numpy()
                all_probs.extend(probs.tolist())

                done = min(start + batch_size, n)
                if done % 160 == 0 or done == n:
                    print(f"    [{done}/{n}] images processed")

        return all_probs

    def predict_batch_from_roi_jpegs(self, jpeg_paths: list, batch_size: int = 16) -> list:
        """
        Batch inference on ROI crop JPEGs using exact ROI-crop training preprocessing.
        """
        all_probs = []
        n = len(jpeg_paths)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        with torch.no_grad():
            for start in range(0, n, batch_size):
                batch_paths = jpeg_paths[start:start + batch_size]
                tensors     = []
                for p in batch_paths:
                    img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                    if img is None:
                        tensors.append(torch.zeros(1, 3, 224, 224))
                        continue
                    gray = img.astype(np.float32)
                    p1, p99 = np.percentile(gray, 1), np.percentile(gray, 99)
                    if p99 > p1:
                        norm = np.clip((gray - p1) / (p99 - p1) * 255.0, 0, 255).astype(np.uint8)
                    else:
                        norm = gray.astype(np.uint8)
                    ch1  = cv2.resize(norm, (224, 224), interpolation=cv2.INTER_AREA)
                    ch2  = clahe.apply(ch1)
                    blur = cv2.GaussianBlur(ch1, (0, 0), sigmaX=3.0)
                    hp   = cv2.subtract(ch1, blur)
                    ch3  = cv2.normalize(hp, None, 0, 255, cv2.NORM_MINMAX)
                    stacked = np.stack([ch1, ch2, ch3], axis=-1)
                    float_img = (stacked.astype(np.float32) / 255.0 - self.mean) / self.std
                    tensors.append(torch.from_numpy(float_img.transpose(2, 0, 1)).unsqueeze(0).float())

                batch   = torch.cat(tensors, dim=0).to(self.device)
                outputs = self.model(batch).squeeze(-1)
                probs   = torch.sigmoid(outputs).cpu().numpy()
                all_probs.extend(probs.tolist())

                done = min(start + batch_size, n)
                if done % 320 == 0 or done == n:
                    print(f"    [{done}/{n}] ROI crops processed")

        return all_probs

    # ------------------------------------------------- helper: ndarray → b64
    @staticmethod
    def to_base64_png(arr: np.ndarray, is_gray: bool = False) -> str:
        """Convert a numpy image array to a base64-encoded PNG string."""
        if arr is None:
            return None
        if is_gray:
            pil_img = Image.fromarray(arr.astype(np.uint8), mode="L")
        else:
            pil_img = Image.fromarray(arr.astype(np.uint8), mode="RGB")
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("utf-8")
