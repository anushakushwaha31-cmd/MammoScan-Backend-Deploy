"""
MammoScan AI - Task 5: Probability Calibration via Temperature Scaling
Learns optimal temperature parameter T on validation logits strictly without touching test data.
Evaluates Brier score, Reliability Diagram, and Expected Calibration Error (ECE) across 10 bins.
Saves outputs/experiments/calibration_results.json and outputs/plots/calibration_reliability_diagram.png.
"""

import os
import sys
import json
import numpy as np
import scipy.optimize as opt
from sklearn.metrics import brier_score_loss, log_loss
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def compute_ece(probs, targets, n_bins=10):
    bin_limits = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    mce = 0.0
    bin_data = []

    for i in range(n_bins):
        low, high = bin_limits[i], bin_limits[i+1]
        mask = (probs >= low) & (probs < high) if i < n_bins - 1 else (probs >= low) & (probs <= high)
        bin_count = np.sum(mask)

        if bin_count > 0:
            bin_acc = np.mean(targets[mask])
            bin_conf = np.mean(probs[mask])
            gap = np.abs(bin_acc - bin_conf)
            ece += (bin_count / len(targets)) * gap
            mce = max(mce, gap)
            bin_data.append({
                'bin': i + 1,
                'range': [round(low, 2), round(high, 2)],
                'count': int(bin_count),
                'confidence': round(float(bin_conf), 4),
                'accuracy': round(float(bin_acc), 4),
                'calibration_gap': round(float(gap), 4)
            })
        else:
            bin_data.append({
                'bin': i + 1,
                'range': [round(low, 2), round(high, 2)],
                'count': 0,
                'confidence': round(float((low + high) / 2), 4),
                'accuracy': 0.0,
                'calibration_gap': 0.0
            })

    return float(ece), float(mce), bin_data


def nll_objective(T, logits, targets):
    scaled_logits = logits / T
    # Numerically stable log loss
    probs = sigmoid(scaled_logits)
    eps = 1e-12
    probs = np.clip(probs, eps, 1 - eps)
    return -np.mean(targets * np.log(probs) + (1 - targets) * np.log(1 - probs))


def main():
    print("="*80)
    print("MAMMOSCAN AI - TASK 5: PROBABILITY CALIBRATION (TEMPERATURE SCALING)")
    print("="*80)

    val_cache = "outputs/experiments/val_logits_targets.npz"
    if not os.path.exists(val_cache):
        raise FileNotFoundError(f"Missing validation predictions cache: {val_cache}")

    data = np.load(val_cache)
    val_logits = np.array(data['logits'])
    val_targets = np.array(data['targets'])
    val_uncal_probs = sigmoid(val_logits)

    # 1. Uncalibrated Validation Metrics
    uncal_brier = brier_score_loss(val_targets, val_uncal_probs)
    uncal_nll = log_loss(val_targets, val_uncal_probs)
    uncal_ece, uncal_mce, uncal_bins = compute_ece(val_uncal_probs, val_targets, n_bins=10)

    print(f"Uncalibrated Validation Metrics:")
    print(f"  NLL Loss:    {uncal_nll:.4f}")
    print(f"  Brier Score: {uncal_brier:.4f}")
    print(f"  ECE (10 bin): {uncal_ece*100:.2f}%")
    print(f"  MCE:          {uncal_mce*100:.2f}%")

    # 2. Temperature Optimization on Validation Set
    res = opt.minimize_scalar(
        nll_objective,
        bounds=(0.1, 10.0),
        method='bounded',
        args=(val_logits, val_targets)
    )
    optimal_T = float(res.x)
    print(f"\nOptimization Converged: Optimal Temperature T = {optimal_T:.4f}")

    # 3. Calibrated Validation Metrics
    cal_logits = val_logits / optimal_T
    cal_probs = sigmoid(cal_logits)

    cal_brier = brier_score_loss(val_targets, cal_probs)
    cal_nll = log_loss(val_targets, cal_probs)
    cal_ece, cal_mce, cal_bins = compute_ece(cal_probs, val_targets, n_bins=10)

    print(f"\nCalibrated Validation Metrics (with T={optimal_T:.4f}):")
    print(f"  NLL Loss:    {cal_nll:.4f} (Improved by {uncal_nll - cal_nll:+.4f})")
    print(f"  Brier Score: {cal_brier:.4f} (Improved by {uncal_brier - cal_brier:+.4f})")
    print(f"  ECE (10 bin): {cal_ece*100:.2f}% (Reduced from {uncal_ece*100:.2f}%)")
    print(f"  MCE:          {cal_mce*100:.2f}%")

    # 4. Save Calibration Configuration
    calib_summary = {
        'method': 'Temperature Scaling',
        'optimal_temperature_T': round(optimal_T, 4),
        'dataset_split_used': 'Validation Cohort (464 images, 235 patients)',
        'test_set_touched': False,
        'uncalibrated_validation_metrics': {
            'nll_loss': round(uncal_nll, 4),
            'brier_score': round(uncal_brier, 4),
            'ece': round(uncal_ece, 4),
            'mce': round(uncal_mce, 4)
        },
        'calibrated_validation_metrics': {
            'nll_loss': round(cal_nll, 4),
            'brier_score': round(cal_brier, 4),
            'ece': round(cal_ece, 4),
            'mce': round(cal_mce, 4)
        },
        'calibration_bins': cal_bins,
        'clinical_disclaimer': 'Model probabilities represent statistical model estimates of malignancy likelihood for whole mammograms and do not substitute for formal clinical BI-RADS or histopathological biopsy findings.'
    }

    calib_json_path = "outputs/experiments/calibration_results.json"
    with open(calib_json_path, 'w') as f:
        json.dump(calib_summary, f, indent=4)
    print(f"\nSaved calibration summary to {calib_json_path}")

    # 5. Plot Reliability Diagram
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Uncalibrated Reliability Diagram
    u_confs = [b['confidence'] for b in uncal_bins if b['count'] > 0]
    u_accs = [b['accuracy'] for b in uncal_bins if b['count'] > 0]
    axes[0].plot([0, 1], [0, 1], 'k--', label='Perfect Calibration')
    axes[0].plot(u_confs, u_accs, 's-', color='#d9534f', lw=2, label=f'Uncalibrated (ECE = {uncal_ece*100:.1f}%)')
    axes[0].bar([b['confidence'] for b in uncal_bins if b['count'] > 0], 
                [b['accuracy'] for b in uncal_bins if b['count'] > 0], 
                width=0.08, alpha=0.25, color='#d9534f', edgecolor='black')
    axes[0].set_xlabel('Mean Predicted Probability', fontsize=11, fontweight='bold')
    axes[0].set_ylabel('Empirical True Positive Fraction', fontsize=11, fontweight='bold')
    axes[0].set_title(f'Uncalibrated Reliability Diagram\n(Brier: {uncal_brier:.4f}, ECE: {uncal_ece*100:.1f}%)', fontsize=12, fontweight='bold')
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1)
    axes[0].legend(loc='upper left', fontsize=10)
    axes[0].grid(True, linestyle='--', alpha=0.5)

    # Calibrated Reliability Diagram
    c_confs = [b['confidence'] for b in cal_bins if b['count'] > 0]
    c_accs = [b['accuracy'] for b in cal_bins if b['count'] > 0]
    axes[1].plot([0, 1], [0, 1], 'k--', label='Perfect Calibration')
    axes[1].plot(c_confs, c_accs, 'o-', color='#2b5c8f', lw=2, label=f'Temperature Scaled (ECE = {cal_ece*100:.1f}%)')
    axes[1].bar([b['confidence'] for b in cal_bins if b['count'] > 0], 
                [b['accuracy'] for b in cal_bins if b['count'] > 0], 
                width=0.08, alpha=0.25, color='#2b5c8f', edgecolor='black')
    axes[1].set_xlabel('Mean Predicted Probability', fontsize=11, fontweight='bold')
    axes[1].set_ylabel('Empirical True Positive Fraction', fontsize=11, fontweight='bold')
    axes[1].set_title(f'Calibrated Reliability Diagram (T = {optimal_T:.3f})\n(Brier: {cal_brier:.4f}, ECE: {cal_ece*100:.1f}%)', fontsize=12, fontweight='bold')
    axes[1].set_xlim(0, 1)
    axes[1].set_ylim(0, 1)
    axes[1].legend(loc='upper left', fontsize=10)
    axes[1].grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    plot_path = "outputs/plots/calibration_reliability_diagram.png"
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"Saved reliability diagram to {plot_path}")

if __name__ == "__main__":
    main()
