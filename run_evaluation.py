"""
MammoScan AI — Train/Test Evaluation Script
============================================
Runs inference on the COMPLETE training and test partitions
using the frozen champion checkpoint (ConvNeXt-Tiny, Class-Weighted BCE).

Computes:
  • R², RMSE, MAE   (probability prediction error metrics)
  • AUROC, PR-AUC, Accuracy, Balanced Accuracy, Precision,
    Recall, Specificity, F1, Brier Score   (classification metrics)

Generates plots:
  • train_test_r2.png
  • train_test_rmse.png
  • train_test_mae.png
  • train_test_metrics_comparison.png
  • train_test_roc_curves.png
  • train_test_pr_curves.png

Run ONCE before starting the Flask application:
    python run_evaluation.py

NOTE: Train metrics are IN-SAMPLE and may be optimistic because
      the model was trained on those images.
      Only test metrics represent held-out generalisation.
"""

import os
import sys
import json
import time
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from sklearn.metrics import (
    r2_score, mean_squared_error, mean_absolute_error,
    roc_auc_score, average_precision_score,
    accuracy_score, balanced_accuracy_score,
    precision_score, recall_score, f1_score,
    roc_curve, precision_recall_curve,
    confusion_matrix, brier_score_loss,
)

# Project root
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from src.inference import InferencePipeline

# Output directories
METRICS_DIR     = os.path.join(BASE_DIR, "outputs", "metrics")
PREDICTIONS_DIR = os.path.join(BASE_DIR, "outputs", "predictions")
PLOTS_DIR       = os.path.join(BASE_DIR, "outputs", "plots")

for d in [METRICS_DIR, PREDICTIONS_DIR, PLOTS_DIR]:
    os.makedirs(d, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_split(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    print(f"  Loaded {len(df):,} rows — {os.path.basename(csv_path)}")
    return df


def resolve_prep_path(row, base_dir: str) -> str:
    p = str(row["preprocessed_path"])
    return p if os.path.isabs(p) else os.path.join(base_dir, p)


def raw_to_calib(raw_probs: np.ndarray, temperature: float) -> np.ndarray:
    """Apply temperature scaling in logit space."""
    eps    = 1e-7
    clipped = np.clip(raw_probs, eps, 1 - eps)
    logits  = np.log(clipped / (1 - clipped))
    return 1.0 / (1.0 + np.exp(-logits / temperature))


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray,
                    threshold: float, split: str) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    return {
        "split":             split,
        "n_samples":         int(len(y_true)),
        "n_positive":        int(y_true.sum()),
        "n_negative":        int((1 - y_true).sum()),
        "threshold":         float(threshold),
        # probability metrics
        "r2":                float(r2_score(y_true, y_prob)),
        "rmse":              float(np.sqrt(mean_squared_error(y_true, y_prob))),
        "mae":               float(mean_absolute_error(y_true, y_prob)),
        "brier_score":       float(brier_score_loss(y_true, y_prob)),
        # classification metrics
        "auroc":             float(roc_auc_score(y_true, y_prob)),
        "pr_auc":            float(average_precision_score(y_true, y_prob)),
        "accuracy":          float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision":         float(precision_score(y_true, y_pred, zero_division=0)),
        "recall":            float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity":       float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
        "f1":                float(f1_score(y_true, y_pred, zero_division=0)),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }


# ─────────────────────────────────────────────────────────────────────────────
# chart helpers
# ─────────────────────────────────────────────────────────────────────────────

BG_PAGE  = "#0d1526"
BG_AX    = "#111827"
C_TRAIN  = "#4f8ef7"
C_TEST   = "#00c8d4"
C_TEXT   = "#e2e8f0"
C_SUB    = "#94a3b8"
C_GRID   = "#1e2d4a"


def style_ax(ax):
    ax.set_facecolor(BG_AX)
    for sp in ax.spines.values():
        sp.set_color(C_GRID)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(colors=C_SUB, labelsize=9)
    ax.yaxis.label.set_color(C_SUB)
    ax.xaxis.label.set_color(C_SUB)
    ax.title.set_color(C_TEXT)
    ax.grid(axis="y", color=C_GRID, linewidth=0.5, linestyle="--")


def bar_plot(ax, train_val, test_val, metric_label, n_train, n_test,
             show_hline=False, fmt=".4f"):
    bars = ax.bar(
        [f"Train\n(n={n_train:,})", f"Test\n(n={n_test:,})"],
        [train_val, test_val],
        color=[C_TRAIN, C_TEST],
        width=0.5,
        edgecolor="none",
        zorder=3,
    )
    if show_hline:
        ax.axhline(0, color=C_SUB, linestyle="--", linewidth=0.9, alpha=0.6)
    for bar, val in zip(bars, [train_val, test_val]):
        yoff = max(abs(train_val), abs(test_val)) * 0.03
        va   = "bottom" if val >= 0 else "top"
        y    = val + yoff if val >= 0 else val - yoff
        ax.text(
            bar.get_x() + bar.get_width() / 2, y,
            f"{val:{fmt}}",
            ha="center", va=va, color=C_TEXT, fontsize=11, fontweight="bold",
        )
    ax.set_title(metric_label, color=C_TEXT, fontsize=11, pad=10)
    style_ax(ax)


# ─────────────────────────────────────────────────────────────────────────────
# individual metric plots
# ─────────────────────────────────────────────────────────────────────────────

def plot_r2(tm, tsm, plots_dir):
    fig, ax = plt.subplots(figsize=(8, 5), facecolor=BG_PAGE)
    bar_plot(ax, tm["r2"], tsm["r2"],
             "R² — Coefficient of Determination\n(Predicted Probabilities vs True Labels)",
             tm["n_samples"], tsm["n_samples"], show_hline=True)
    ax.set_ylabel("R²", fontsize=11)
    ax.set_xlabel("Partition", fontsize=11)
    fig.tight_layout(pad=2)
    out = os.path.join(plots_dir, "train_test_r2.png")
    fig.savefig(out, dpi=150, facecolor=BG_PAGE, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {out}")


def plot_rmse(tm, tsm, plots_dir):
    fig, ax = plt.subplots(figsize=(8, 5), facecolor=BG_PAGE)
    bar_plot(ax, tm["rmse"], tsm["rmse"],
             "RMSE — Root Mean Squared Error\n(Predicted Probabilities vs True Labels)",
             tm["n_samples"], tsm["n_samples"])
    ax.set_ylabel("RMSE", fontsize=11)
    ax.set_xlabel("Partition", fontsize=11)
    fig.tight_layout(pad=2)
    out = os.path.join(plots_dir, "train_test_rmse.png")
    fig.savefig(out, dpi=150, facecolor=BG_PAGE, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {out}")


def plot_mae(tm, tsm, plots_dir):
    fig, ax = plt.subplots(figsize=(8, 5), facecolor=BG_PAGE)
    bar_plot(ax, tm["mae"], tsm["mae"],
             "MAE — Mean Absolute Error\n(Predicted Probabilities vs True Labels)",
             tm["n_samples"], tsm["n_samples"])
    ax.set_ylabel("MAE", fontsize=11)
    ax.set_xlabel("Partition", fontsize=11)
    fig.tight_layout(pad=2)
    out = os.path.join(plots_dir, "train_test_mae.png")
    fig.savefig(out, dpi=150, facecolor=BG_PAGE, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {out}")


def plot_combined(tm, tsm, plots_dir):
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), facecolor=BG_PAGE)
    pairs = [
        ("r2",   "R²",   True),
        ("rmse", "RMSE", False),
        ("mae",  "MAE",  False),
    ]
    for ax, (key, label, hline) in zip(axes, pairs):
        bar_plot(ax, tm[key], tsm[key],
                 f"{label}\nTrain (n={tm['n_samples']:,}) | Test (n={tsm['n_samples']:,})",
                 tm["n_samples"], tsm["n_samples"], show_hline=hline, fmt=".4f")
        ax.set_ylabel(label, fontsize=10)

    fig.suptitle(
        "MammoScan AI — Probability Prediction Metrics (Train vs Test)",
        color=C_TEXT, fontsize=13, y=1.02,
    )
    fig.tight_layout(pad=2)
    out = os.path.join(plots_dir, "train_test_metrics_comparison.png")
    fig.savefig(out, dpi=150, facecolor=BG_PAGE, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {out}")


def plot_roc_curves(train_y, train_p, test_y, test_p, plots_dir):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=BG_PAGE)
    for ax, y, p, title, color in zip(
        axes,
        [train_y, test_y],
        [train_p, test_p],
        ["Train / In-sample", "Test / Held-out"],
        [C_TRAIN, C_TEST],
    ):
        style_ax(ax)
        fpr, tpr, _ = roc_curve(y, p)
        auc = roc_auc_score(y, p)
        ax.plot(fpr, tpr, color=color, lw=2.5, label=f"AUC = {auc:.4f}")
        ax.plot([0, 1], [0, 1], "--", color=C_GRID, lw=1.2, label="Chance")
        ax.fill_between(fpr, tpr, alpha=0.08, color=color)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(f"ROC Curve — {title}")
        ax.legend(framealpha=0, labelcolor=C_TEXT, fontsize=9)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)

    fig.suptitle("MammoScan AI — ROC Curves", color=C_TEXT, fontsize=13)
    fig.tight_layout(pad=2)
    out = os.path.join(plots_dir, "train_test_roc_curves.png")
    fig.savefig(out, dpi=150, facecolor=BG_PAGE, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {out}")


def plot_pr_curves(train_y, train_p, test_y, test_p, plots_dir):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=BG_PAGE)
    for ax, y, p, title, color in zip(
        axes,
        [train_y, test_y],
        [train_p, test_p],
        ["Train / In-sample", "Test / Held-out"],
        [C_TRAIN, C_TEST],
    ):
        style_ax(ax)
        prec, rec, _ = precision_recall_curve(y, p)
        ap       = average_precision_score(y, p)
        baseline = float(y.mean())
        ax.plot(rec, prec, color=color, lw=2.5, label=f"AP = {ap:.4f}")
        ax.axhline(baseline, color=C_GRID, linestyle="--", lw=1.2,
                   label=f"Baseline ({baseline:.3f})")
        ax.fill_between(rec, prec, alpha=0.08, color=color)
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title(f"Precision-Recall — {title}")
        ax.legend(framealpha=0, labelcolor=C_TEXT, fontsize=9)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)

    fig.suptitle("MammoScan AI — Precision-Recall Curves", color=C_TEXT, fontsize=13)
    fig.tight_layout(pad=2)
    out = os.path.join(plots_dir, "train_test_pr_curves.png")
    fig.savefig(out, dpi=150, facecolor=BG_PAGE, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {out}")


# ─────────────────────────────────────────────────────────────────────────────
# main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    sep = "=" * 68
    print(f"\n{sep}")
    print("  MammoScan AI — Train/Test Evaluation Script")
    print(sep)

    # 1. Load model
    print("\n[1/7] Loading champion checkpoint …")
    pipeline = InferencePipeline()

    # 2. Load splits
    print("\n[2/7] Loading split manifests …")
    roi_manifest_path = os.path.join(BASE_DIR, "outputs", "improvement", "roi_manifest.csv")
    if pipeline.input_type == "roi_crop" and os.path.exists(roi_manifest_path):
        roi_df = pd.read_csv(roi_manifest_path)
        train_df = roi_df[roi_df["split"] == "train"].reset_index(drop=True)
        test_df  = roi_df[roi_df["split"] == "test"].reset_index(drop=True)
        print(f"  Loaded ROI crops — train: {len(train_df):,}, test: {len(test_df):,}")

        def get_crop_paths(df_part):
            paths = []
            for _, r in df_part.iterrows():
                p = str(r["local_jpeg"])
                paths.append(p if os.path.isabs(p) else os.path.join(BASE_DIR, p))
            return paths

        # 3. Train inference
        print(f"\n[3/7] Running inference on ROI training partition ({len(train_df):,} crops) …")
        t0 = time.time()
        train_raw = np.array(pipeline.predict_batch_from_roi_jpegs(get_crop_paths(train_df), batch_size=16))
        print(f"      Done in {time.time()-t0:.1f}s")

        # 4. Test inference
        print(f"\n[4/7] Running inference on ROI test partition ({len(test_df):,} crops) …")
        t0 = time.time()
        test_raw = np.array(pipeline.predict_batch_from_roi_jpegs(get_crop_paths(test_df), batch_size=16))
        print(f"      Done in {time.time()-t0:.1f}s")
    else:
        train_df = load_split(os.path.join(BASE_DIR, "outputs", "splits", "train.csv"))
        test_df  = load_split(os.path.join(BASE_DIR, "outputs", "splits", "test.csv"))

        # 3. Train inference
        print(f"\n[3/7] Running inference on training partition ({len(train_df):,} images) …")
        print("      (using preprocessed image cache — this may take several minutes on CPU)\n")
        t0 = time.time()
        train_prep = [resolve_prep_path(r, BASE_DIR) for _, r in train_df.iterrows()]
        train_raw  = np.array(pipeline.predict_batch_from_preprocessed(train_prep, batch_size=16))
        print(f"      Done in {time.time()-t0:.1f}s")

        # 4. Test inference
        print(f"\n[4/7] Running inference on test partition ({len(test_df):,} images) …")
        t0 = time.time()
        test_prep = [resolve_prep_path(r, BASE_DIR) for _, r in test_df.iterrows()]
        test_raw  = np.array(pipeline.predict_batch_from_preprocessed(test_prep,  batch_size=16))
        print(f"      Done in {time.time()-t0:.1f}s")

    threshold   = pipeline.threshold
    temperature = pipeline.temperature

    # Apply temperature calibration
    train_calib = raw_to_calib(train_raw, temperature)
    test_calib  = raw_to_calib(test_raw,  temperature)

    # True labels
    train_y = train_df["binary_target"].values.astype(int)
    test_y  = test_df["binary_target"].values.astype(int)

    # 5. Metrics
    print("\n[5/7] Computing metrics …")
    tm  = compute_metrics(train_y, train_calib, threshold, "train")
    tsm = compute_metrics(test_y,  test_calib,  threshold, "test")

    print(f"\n  {'Metric':<22} {'Train':>10} {'Test':>10}")
    print(f"  {'-'*42}")
    for k in ["r2", "rmse", "mae", "brier_score", "auroc", "pr_auc",
              "accuracy", "balanced_accuracy", "precision", "recall",
              "specificity", "f1"]:
        print(f"  {k:<22} {tm[k]:>10.4f} {tsm[k]:>10.4f}")

    # 6. Save JSON + CSV
    print("\n[6/7] Saving metric artifacts …")

    all_metrics = {
        "train": tm,
        "test":  tsm,
        "metadata": {
            "probability_type": "calibrated (temperature-scaled)",
            "temperature":       temperature,
            "threshold":         threshold,
            "model":             pipeline.model_name,
            "note": (
                "Train metrics are IN-SAMPLE and may be optimistic because "
                "the model was trained on those images.  "
                "Only test metrics represent held-out generalisation."
            ),
        },
    }
    jpath = os.path.join(METRICS_DIR, "train_test_probability_metrics.json")
    with open(jpath, "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"  ✓ {jpath}")

    cpath = os.path.join(METRICS_DIR, "train_test_probability_metrics.csv")
    pd.DataFrame([tm, tsm]).to_csv(cpath, index=False)
    print(f"  ✓ {cpath}")

    # Prediction tables
    for df_src, raw, calib, y, name in [
        (train_df, train_raw, train_calib, train_y, "train"),
        (test_df,  test_raw,  test_calib,  test_y,  "test"),
    ]:
        keep_cols = [c for c in ["series_uid", "local_jpeg", "patient_id", "binary_target", "label"] if c in df_src.columns]
        pred_df = df_src[keep_cols].copy()
        pred_df["raw_probability"]       = np.round(raw,   6)
        pred_df["calibrated_probability"]= np.round(calib, 6)
        pred_df["predicted_class"]       = (calib >= threshold).astype(int)
        pred_df["correct"]               = (pred_df["predicted_class"] == y).astype(int)
        ppath = os.path.join(PREDICTIONS_DIR, f"{name}_predictions.csv")
        pred_df.to_csv(ppath, index=False)
        print(f"  ✓ {ppath}  ({len(pred_df):,} rows)")

    # 7. Plots
    print("\n[7/7] Generating plots …")
    plot_r2(tm, tsm, PLOTS_DIR)
    plot_rmse(tm, tsm, PLOTS_DIR)
    plot_mae(tm, tsm, PLOTS_DIR)
    plot_combined(tm, tsm, PLOTS_DIR)
    plot_roc_curves(train_y, train_calib, test_y, test_calib, PLOTS_DIR)
    plot_pr_curves(train_y,  train_calib, test_y, test_calib, PLOTS_DIR)

    print(f"\n{sep}")
    print("  EVALUATION COMPLETE")
    print(f"{sep}")
    print(f"\n  ⚠  Train metrics are in-sample (potentially optimistic).")
    print(f"     Only test metrics represent held-out generalisation.\n")
    print("  You can now start the Flask application:")
    print("  → python app.py\n")


if __name__ == "__main__":
    main()
