"""Imbalance-aware evaluation metrics and publication-grade figure generator.

Evaluates fraud detection models using PR-AUC (primary), minority-class F1,
Precision, Recall, ROC-AUC, and Confusion Matrix counts (TP, FP, TN, FN),
never relying on raw accuracy. Generates 300 DPI matplotlib/seaborn figures.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for reliable headless rendering
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_imbalance_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute imbalance-aware classification metrics and confusion matrix counts."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    y_pred = (y_p >= threshold).astype(int)

    has_both_classes = len(np.unique(y_t)) == 2
    pr_auc = float(average_precision_score(y_t, y_p)) if has_both_classes else 0.0
    roc_auc = float(roc_auc_score(y_t, y_p)) if has_both_classes else 0.5

    precision = float(precision_score(y_t, y_pred, zero_division=0))
    recall = float(recall_score(y_t, y_pred, zero_division=0))
    f1 = float(f1_score(y_t, y_pred, zero_division=0))

    tn, fp, fn, tp = confusion_matrix(y_t, y_pred, labels=[0, 1]).ravel()
    return {
        "pr_auc": round(pr_auc, 5),
        "f1": round(f1, 5),
        "precision": round(precision, 5),
        "recall": round(recall, 5),
        "roc_auc": round(roc_auc, 5),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "threshold": round(float(threshold), 4),
    }


def find_optimal_f1_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    min_thresh: float = 0.15,
    max_thresh: float = 0.85,
) -> float:
    """Find probability threshold maximizing minority-class F1 on a reference set."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    if len(np.unique(y_t)) < 2:
        return 0.5

    precisions, recalls, thresholds = precision_recall_curve(y_t, y_p)
    if len(thresholds) == 0:
        return 0.5

    f1_scores = (2.0 * precisions[:-1] * recalls[:-1]) / np.maximum(
        precisions[:-1] + recalls[:-1], 1e-9
    )
    valid_mask = (thresholds >= min_thresh) & (thresholds <= max_thresh)
    if not np.any(valid_mask):
        best_idx = int(np.argmax(f1_scores))
        return float(np.clip(thresholds[best_idx], min_thresh, max_thresh))

    masked_f1 = np.where(valid_mask, f1_scores, -1.0)
    best_idx = int(np.argmax(masked_f1))
    return float(thresholds[best_idx])


def _apply_publication_style() -> None:
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#FAFBFD",
            "axes.edgecolor": "#CBD5E1",
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.alpha": 0.75,
            "font.family": "DejaVu Sans",
            "axes.titleweight": "bold",
            "axes.labelweight": "semibold",
        }
    )


def plot_pr_auc_timeline(
    metrics_df: pd.DataFrame,
    drift_events: List[Dict],
    output_path: str | Path,
    sudden_drift_batch: int = 7,
    gradual_start_batch: int = 13,
) -> Path:
    """Generate 300 DPI PR-AUC timeline comparing models across batches with drift overlays."""
    _apply_publication_style()
    fig, ax = plt.subplots(figsize=(11.5, 5.6), dpi=300)

    palette = {
        "adaptive_ensemble": ("#0F766E", "-", 2.8, "o", "Proposed Adaptive Ensemble"),
        "static_equal_ensemble": ("#1D4ED8", "--", 2.1, "s", "Static Equal-Weight Ensemble"),
        "xgboost": ("#D97706", ":", 1.8, "^", "Static XGBoost"),
        "catboost": ("#7C3AED", "-.", 1.7, "d", "Static CatBoost"),
        "logistic_regression": ("#94A3B8", ":", 1.5, "x", "Logistic Regression"),
    }

    # Shade gradual drift phase
    max_batch = int(metrics_df["batch_id"].max())
    ax.axvspan(
        gradual_start_batch,
        max_batch,
        color="#FEF3C7",
        alpha=0.42,
        label="Gradual Drift Phase (ATO Shift)",
    )
    ax.axvline(
        sudden_drift_batch,
        color="#DC2626",
        linestyle="--",
        linewidth=1.8,
        alpha=0.85,
        label=f"Sudden Drift Onset (Batch {sudden_drift_batch})",
    )

    for model_key, (color, ls, lw, marker, label) in palette.items():
        sub = metrics_df[metrics_df["model"] == model_key].sort_values("batch_id")
        if sub.empty:
            continue
        ax.plot(
            sub["batch_id"],
            sub["pr_auc"],
            color=color,
            linestyle=ls,
            linewidth=lw,
            marker=marker,
            markersize=5.2,
            label=label,
            alpha=0.95,
        )

    # Mark confirmed drift-triggered adaptation points
    detected_batches = [
        ev["batch_id"] for ev in drift_events if ev.get("drift_detected", False)
    ]
    adapt_sub = metrics_df[metrics_df["model"] == "adaptive_ensemble"].set_index("batch_id")
    if detected_batches and not adapt_sub.empty:
        valid_db = [b for b in detected_batches if b in adapt_sub.index]
        if valid_db:
            ax.scatter(
                valid_db,
                [adapt_sub.loc[b, "pr_auc"] for b in valid_db],
                s=115,
                facecolors="none",
                edgecolors="#DC2626",
                linewidths=2.0,
                zorder=6,
                label="Drift Triggered Selective Retrain",
            )

    ax.set_title(
        "Prequential PR-AUC Across Transaction Batches (E5: Combined Noise + Concept Drift)",
        pad=14,
    )
    ax.set_xlabel("Sequential Transaction Batch ID")
    ax.set_ylabel("Precision-Recall AUC (PR-AUC)")
    ax.set_ylim(-0.02, 1.05)
    ax.set_xticks(sorted(metrics_df["batch_id"].unique()))
    ax.legend(loc="lower left", ncol=2, frameon=True, facecolor="white", framealpha=0.92, fontsize=8.8)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_weights_evolution(
    weights_df: pd.DataFrame,
    drift_events: List[Dict],
    output_path: str | Path,
    sudden_drift_batch: int = 7,
    gradual_start_batch: int = 13,
) -> Path:
    """Generate 300 DPI visualization of dynamic base-learner weight evolution."""
    _apply_publication_style()
    df = weights_df.sort_values("batch_id").copy()

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11.0, 6.8), dpi=300, sharex=True, gridspec_kw={"height_ratios": [1.25, 1.0]}
    )

    model_styles = [
        ("random_forest", "#2563EB", "Random Forest"),
        ("xgboost", "#EA580C", "XGBoost"),
        ("lightgbm", "#0D9488", "LightGBM"),
        ("catboost", "#7C3AED", "CatBoost"),
    ]

    # Top panel: Line trajectories of dynamic weights
    for col, color, label in model_styles:
        if col in df.columns:
            ax1.plot(
                df["batch_id"],
                df[col],
                label=label,
                color=color,
                linewidth=2.3,
                marker="o",
                markersize=4.8,
            )

    ax1.axhline(0.25, color="#64748B", linestyle=":", linewidth=1.2, label="Equal Weight (0.25)")
    ax1.axvline(sudden_drift_batch, color="#DC2626", linestyle="--", linewidth=1.5, alpha=0.8)
    ax1.axvspan(gradual_start_batch, int(df["batch_id"].max()), color="#FEF3C7", alpha=0.38)
    ax1.set_ylabel("Ensemble Weight")
    ax1.set_ylim(0.0, max(0.55, float(df[[c for c, _, _ in model_styles]].max().max()) + 0.08))
    ax1.set_title("Dynamic Performance-Based Model Weight Evolution (E5 Combined Stress Test)", pad=12)
    ax1.legend(loc="upper right", ncol=3, frameon=True, facecolor="white", fontsize=8.8)

    # Bottom panel: Stacked proportion area chart + drift trigger vertical ticks
    cols_present = [c for c, _, _ in model_styles if c in df.columns]
    colors_present = [clr for c, clr, _ in model_styles if c in df.columns]
    labels_present = [lbl for c, _, lbl in model_styles if c in df.columns]

    ax2.stackplot(
        df["batch_id"],
        [df[c].to_numpy() for c in cols_present],
        labels=labels_present,
        colors=colors_present,
        alpha=0.82,
    )
    detected_batches = [
        ev["batch_id"] for ev in drift_events if ev.get("drift_detected", False)
    ]
    for idx, b in enumerate(detected_batches):
        ax2.axvline(
            b,
            color="#FFFFFF",
            linestyle="-",
            linewidth=1.8,
            alpha=0.9,
        )
        ax2.axvline(
            b,
            color="#DC2626",
            linestyle="--",
            linewidth=1.3,
            label="Drift Trigger" if idx == 0 else None,
        )

    ax2.set_xlabel("Sequential Transaction Batch ID")
    ax2.set_ylabel("Weight Share")
    ax2.set_ylim(0.0, 1.0)
    ax2.set_xticks(df["batch_id"].unique())
    if detected_batches:
        ax2.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.8)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_e1_e7_comparison(
    summary_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Generate 300 DPI grouped bar chart comparing models across Experiments E1–E7."""
    _apply_publication_style()

    # Select canonical experiments and key comparative models
    exp_order = [
        "E1_clean",
        "E2_missing_10",
        "E2_missing_20",
        "E2_missing_30",
        "E3_noise",
        "E4_drift",
        "E5_combined",
        "E7_ablation_combined",
    ]
    exp_labels = {
        "E1_clean": "E1\nClean",
        "E2_missing_10": "E2a\n10% Miss",
        "E2_missing_20": "E2b\n20% Miss",
        "E2_missing_30": "E2c\n30% Miss",
        "E3_noise": "E3\nFeat+Lbl Noise",
        "E4_drift": "E4\nSudden+Grad Drift",
        "E5_combined": "E5\nNoise+Drift",
        "E7_ablation_combined": "E7\nAblation (E5)",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6), dpi=300, gridspec_kw={"width_ratios": [2.2, 1.0]})

    # Left subplot: E1-E5 comparison (LR, Best Static Single, Static Equal Ensemble, Proposed Adaptive)
    main_exps = [e for e in exp_order[:-1] if e in summary_df["experiment"].unique()]
    model_specs = [
        ("logistic_regression", "Logistic Regression", "#94A3B8"),
        ("xgboost", "Static XGBoost", "#F59E0B"),
        ("static_equal_ensemble", "Static Equal Ensemble", "#2563EB"),
        ("adaptive_ensemble", "Proposed Adaptive Ensemble", "#0F766E"),
    ]

    x = np.arange(len(main_exps))
    width = 0.19
    for idx, (m_key, m_label, color) in enumerate(model_specs):
        vals = []
        for exp in main_exps:
            row = summary_df[(summary_df["experiment"] == exp) & (summary_df["model"] == m_key)]
            vals.append(float(row["mean_pr_auc"].iloc[0]) if not row.empty else 0.0)
        bars = ax1.bar(x + (idx - 1.5) * width, vals, width, label=m_label, color=color, edgecolor="white", linewidth=0.6)
        for bar, v in zip(bars, vals):
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 0.012,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                rotation=90 if len(main_exps) > 5 else 0,
                color="#1E293B",
            )

    ax1.set_title("Benchmark PR-AUC Across Experiments E1–E5 (E6 Comparison)", pad=12)
    ax1.set_xticks(x)
    ax1.set_xticklabels([exp_labels.get(e, e) for e in main_exps], fontsize=9)
    ax1.set_ylabel("Mean Batch PR-AUC")
    ax1.set_ylim(0.0, 1.12)
    ax1.legend(loc="lower left", frameon=True, facecolor="white", fontsize=8.5)

    # Right subplot: E7 Ablation Study on E5 Combined Stress Test
    ablation_models = [
        ("static_equal_ensemble", "Static\nEnsemble", "#64748B"),
        ("ablation_weighting_only", "Weighting\nOnly (E7b)", "#3B82F6"),
        ("ablation_retrain_only", "Retrain\nOnly (E7a)", "#F59E0B"),
        ("adaptive_ensemble", "Full Adaptive\nEnsemble", "#0F766E"),
    ]
    ab_df = summary_df[summary_df["experiment"].isin(["E5_combined", "E7_ablation_combined"])]
    ab_vals_pr = []
    ab_vals_f1 = []
    ab_labels = []
    ab_colors = []
    for m_key, m_lbl, clr in ablation_models:
        row = ab_df[ab_df["model"] == m_key]
        if not row.empty:
            ab_vals_pr.append(float(row["mean_pr_auc"].iloc[-1]))
            ab_vals_f1.append(float(row["mean_f1"].iloc[-1]))
            ab_labels.append(m_lbl)
            ab_colors.append(clr)

    xa = np.arange(len(ab_labels))
    w_a = 0.36
    b1 = ax2.bar(xa - w_a / 2, ab_vals_pr, w_a, label="PR-AUC", color=ab_colors, edgecolor="white")
    b2 = ax2.bar(xa + w_a / 2, ab_vals_f1, w_a, label="F1-Score", color=ab_colors, alpha=0.52, hatch="//", edgecolor="#1E293B", linewidth=0.5)

    for bar, v in zip(b1, ab_vals_pr):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    for bar, v in zip(b2, ab_vals_f1):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)

    ax2.set_title("E7 Ablation Study (Combined Noise + Drift)", pad=12)
    ax2.set_xticks(xa)
    ax2.set_xticklabels(ab_labels, fontsize=8.5)
    ax2.set_ylabel("Score")
    ax2.set_ylim(0.0, 1.12)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.5)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out
