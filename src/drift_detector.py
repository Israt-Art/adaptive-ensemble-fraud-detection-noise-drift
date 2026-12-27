"""Pure NumPy/SciPy Concept Drift Detection for Sequential Financial Streams.

Combines three complementary statistical detectors with zero external streaming
library dependencies:
1. Page-Hinkley Test on streaming error/degradation signal (1 - PR-AUC).
2. Sliding-Window PR-AUC Drop Monitor for abrupt or sustained performance loss.
3. Feature & Score Distribution Shift Monitor via two-sample KS-test and
   Population Stability Index (PSI).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def compute_psi(
    reference: np.ndarray, current: np.ndarray, n_bins: int = 10, eps: float = 1e-6
) -> float:
    """Compute Population Stability Index (PSI) between reference and current arrays."""
    ref = reference[~np.isnan(reference)]
    cur = current[~np.isnan(current)]
    if len(ref) < 10 or len(cur) < 10:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 3:
        # Fallback for binary / low-cardinality indicators
        ref_mean = float(np.clip(np.mean(ref), eps, 1.0 - eps))
        cur_mean = float(np.clip(np.mean(cur), eps, 1.0 - eps))
        return float(
            (cur_mean - ref_mean) * np.log(cur_mean / ref_mean)
            + ((1.0 - cur_mean) - (1.0 - ref_mean))
            * np.log((1.0 - cur_mean) / (1.0 - ref_mean))
        )

    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    ref_pct = np.clip(ref_counts / max(1, len(ref)), eps, 1.0)
    cur_pct = np.clip(cur_counts / max(1, len(cur)), eps, 1.0)
    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return max(0.0, psi)


class PageHinkleyMonitor:
    """One-sided Page-Hinkley sequential change-point detector.

    Monitors a degradation metric x_t (higher = worse, e.g., 1 - PR-AUC).
    Triggers when cumulative upward deviation exceeds threshold `lambda_thresh`.
    """

    def __init__(
        self,
        delta: float = 0.015,
        lambda_thresh: float = 0.14,
        min_instances: int = 3,
    ) -> None:
        self.delta = delta
        self.lambda_thresh = lambda_thresh
        self.min_instances = min_instances
        self.reset()

    def reset(self) -> None:
        self.n_seen: int = 0
        self.running_mean: float = 0.0
        self.cum_sum: float = 0.0
        self.min_cum_sum: float = 0.0
        self.last_ph_stat: float = 0.0

    def update(self, value: float) -> Tuple[bool, float]:
        self.n_seen += 1
        self.running_mean += (value - self.running_mean) / self.n_seen
        self.cum_sum += value - self.running_mean - self.delta
        self.min_cum_sum = min(self.min_cum_sum, self.cum_sum)
        ph_stat = float(self.cum_sum - self.min_cum_sum)
        self.last_ph_stat = ph_stat
        detected = (self.n_seen >= self.min_instances) and (ph_stat > self.lambda_thresh)
        return detected, ph_stat


class PerformanceDropMonitor:
    """Sliding-window PR-AUC degradation monitor."""

    def __init__(
        self,
        window_size: int = 4,
        warning_drop: float = 0.055,
        drift_drop: float = 0.095,
    ) -> None:
        self.window_size = window_size
        self.warning_drop = warning_drop
        self.drift_drop = drift_drop
        self.history: Deque[float] = deque(maxlen=window_size)

    def reset(self, seed_score: Optional[float] = None) -> None:
        self.history.clear()
        if seed_score is not None:
            self.history.append(float(seed_score))

    def update(self, pr_auc: float) -> Tuple[bool, bool, float, float]:
        if len(self.history) < 2:
            self.history.append(float(pr_auc))
            return False, False, 0.0, float(pr_auc)

        ref_mean = float(np.mean(self.history))
        drop = max(0.0, ref_mean - float(pr_auc))
        is_drift = drop >= self.drift_drop
        is_warning = (not is_drift) and (drop >= self.warning_drop)

        # Only append stable observations to reference window so sudden crashes
        # do not immediately pull down the baseline before adaptation.
        if not is_drift:
            self.history.append(float(pr_auc))

        return is_drift, is_warning, drop, ref_mean


class DistributionShiftMonitor:
    """Multivariate feature & score shift detector using KS-test and PSI."""

    def __init__(
        self,
        ks_alpha: float = 0.01,
        ks_stat_min: float = 0.12,
        ks_feature_fraction_thresh: float = 0.30,
        mean_psi_thresh: float = 0.18,
        max_psi_thresh: float = 0.35,
    ) -> None:
        self.ks_alpha = ks_alpha
        self.ks_stat_min = ks_stat_min
        self.ks_feature_fraction_thresh = ks_feature_fraction_thresh
        self.mean_psi_thresh = mean_psi_thresh
        self.max_psi_thresh = max_psi_thresh
        self.reference_df: Optional[pd.DataFrame] = None
        self.reference_scores: Optional[np.ndarray] = None

    def set_reference(
        self, X_ref: pd.DataFrame, scores_ref: Optional[np.ndarray] = None
    ) -> None:
        self.reference_df = X_ref.copy()
        self.reference_scores = (
            np.asarray(scores_ref, dtype=float).copy()
            if scores_ref is not None
            else None
        )

    def evaluate(
        self, X_cur: pd.DataFrame, scores_cur: Optional[np.ndarray] = None
    ) -> Dict:
        if self.reference_df is None:
            self.set_reference(X_cur, scores_cur)
            return {
                "dist_drift": False,
                "mean_psi": 0.0,
                "max_psi": 0.0,
                "score_psi": 0.0,
                "ks_fraction": 0.0,
                "ks_drifted_features": [],
            }

        psi_values: List[float] = []
        drifted_features: List[str] = []
        cols = [c for c in self.reference_df.columns if c in X_cur.columns]

        for col in cols:
            ref_vals = self.reference_df[col].to_numpy(dtype=float)
            cur_vals = X_cur[col].to_numpy(dtype=float)
            ref_clean = ref_vals[~np.isnan(ref_vals)]
            cur_clean = cur_vals[~np.isnan(cur_vals)]
            if len(ref_clean) < 10 or len(cur_clean) < 10:
                continue

            psi_val = compute_psi(ref_clean, cur_clean)
            psi_values.append(psi_val)

            ks_res = ks_2samp(ref_clean, cur_clean, method="asymp")
            if (ks_res.pvalue < self.ks_alpha) and (ks_res.statistic >= self.ks_stat_min):
                drifted_features.append(col)

        mean_psi = float(np.mean(psi_values)) if psi_values else 0.0
        max_psi = float(np.max(psi_values)) if psi_values else 0.0
        ks_fraction = len(drifted_features) / max(1, len(cols))

        score_psi = 0.0
        if self.reference_scores is not None and scores_cur is not None:
            score_psi = compute_psi(
                self.reference_scores, np.asarray(scores_cur, dtype=float)
            )

        dist_drift = (
            (mean_psi >= self.mean_psi_thresh)
            or (max_psi >= self.max_psi_thresh and ks_fraction >= 0.20)
            or (ks_fraction >= self.ks_feature_fraction_thresh)
            or (score_psi >= 0.28)
        )
        return {
            "dist_drift": bool(dist_drift),
            "mean_psi": round(mean_psi, 5),
            "max_psi": round(max_psi, 5),
            "score_psi": round(score_psi, 5),
            "ks_fraction": round(ks_fraction, 5),
            "ks_drifted_features": drifted_features,
        }


@dataclass
class DriftEvent:
    """Structured record of a batch-level drift evaluation."""

    batch_id: int
    drift_detected: bool
    warning_detected: bool
    drift_type: str
    triggers: List[str] = field(default_factory=list)
    page_hinkley_stat: float = 0.0
    pr_auc: float = 0.0
    pr_auc_ref: float = 0.0
    pr_auc_drop: float = 0.0
    mean_psi: float = 0.0
    max_psi: float = 0.0
    score_psi: float = 0.0
    ks_fraction: float = 0.0
    ks_drifted_features: List[str] = field(default_factory=list)
    severity_score: float = 0.0

    def to_dict(self) -> Dict:
        return {
            "batch_id": int(self.batch_id),
            "drift_detected": bool(self.drift_detected),
            "warning_detected": bool(self.warning_detected),
            "drift_type": self.drift_type,
            "triggers": list(self.triggers),
            "page_hinkley_stat": round(float(self.page_hinkley_stat), 5),
            "pr_auc": round(float(self.pr_auc), 5),
            "pr_auc_ref": round(float(self.pr_auc_ref), 5),
            "pr_auc_drop": round(float(self.pr_auc_drop), 5),
            "mean_psi": round(float(self.mean_psi), 5),
            "max_psi": round(float(self.max_psi), 5),
            "score_psi": round(float(self.score_psi), 5),
            "ks_fraction": round(float(self.ks_fraction), 5),
            "ks_drifted_features": list(self.ks_drifted_features),
            "severity_score": round(float(self.severity_score), 4),
        }


class ConceptDriftDetector:
    """Unified drift detector combining Page-Hinkley, PR-AUC drop, and KS/PSI."""

    def __init__(
        self,
        ph_delta: float = 0.015,
        ph_lambda: float = 0.14,
        pr_auc_warning_drop: float = 0.055,
        pr_auc_drift_drop: float = 0.095,
        mean_psi_thresh: float = 0.18,
        cooldown_batches: int = 1,
    ) -> None:
        self.ph_monitor = PageHinkleyMonitor(
            delta=ph_delta, lambda_thresh=ph_lambda, min_instances=3
        )
        self.perf_monitor = PerformanceDropMonitor(
            window_size=4,
            warning_drop=pr_auc_warning_drop,
            drift_drop=pr_auc_drift_drop,
        )
        self.dist_monitor = DistributionShiftMonitor(mean_psi_thresh=mean_psi_thresh)
        self.cooldown_batches = cooldown_batches
        self.last_drift_batch: int = -999
        self.events: List[DriftEvent] = []

    def initialize_reference(
        self,
        X_ref: pd.DataFrame,
        scores_ref: Optional[np.ndarray] = None,
        initial_pr_auc: Optional[float] = None,
    ) -> None:
        self.dist_monitor.set_reference(X_ref, scores_ref)
        if initial_pr_auc is not None:
            self.perf_monitor.reset(seed_score=initial_pr_auc)
            self.ph_monitor.reset()
            self.ph_monitor.update(1.0 - float(initial_pr_auc))

    def update(
        self,
        batch_id: int,
        X_batch: pd.DataFrame,
        pr_auc: float,
        y_prob: Optional[np.ndarray] = None,
    ) -> DriftEvent:
        """Evaluate current batch for concept or covariate drift."""
        degradation = 1.0 - float(pr_auc)
        ph_drift, ph_stat = self.ph_monitor.update(degradation)
        perf_drift, perf_warn, pr_drop, pr_ref = self.perf_monitor.update(pr_auc)
        dist_res = self.dist_monitor.evaluate(X_batch, y_prob)

        triggers: List[str] = []
        if ph_drift:
            triggers.append("page_hinkley")
        if perf_drift:
            triggers.append("pr_auc_drop")
        if dist_res["dist_drift"]:
            triggers.append("ks_psi_shift")

        in_cooldown = (batch_id - self.last_drift_batch) <= self.cooldown_batches
        perf_triggered = ph_drift or perf_drift
        dist_triggered = bool(dist_res["dist_drift"])

        # Confirmed drift when performance degrades OR strong multivariate shift occurs
        strong_dist = dist_triggered and (
            dist_res["mean_psi"] >= 0.25 or dist_res["ks_fraction"] >= 0.35 or perf_warn
        )
        drift_detected = (not in_cooldown) and (perf_triggered or strong_dist)
        warning_detected = (not drift_detected) and (perf_warn or dist_triggered)

        if drift_detected:
            if perf_triggered and dist_triggered:
                drift_type = "combined_drift"
            elif perf_triggered:
                drift_type = "concept_drift"
            else:
                drift_type = "distribution_drift"
        elif warning_detected:
            drift_type = "warning"
        else:
            drift_type = "none"

        severity = min(
            1.0,
            0.45 * min(1.0, pr_drop / max(1e-6, self.perf_monitor.drift_drop))
            + 0.30 * min(1.0, ph_stat / max(1e-6, self.ph_monitor.lambda_thresh))
            + 0.25 * min(1.0, dist_res["mean_psi"] / max(1e-6, self.dist_monitor.mean_psi_thresh)),
        )

        event = DriftEvent(
            batch_id=batch_id,
            drift_detected=drift_detected,
            warning_detected=warning_detected,
            drift_type=drift_type,
            triggers=triggers,
            page_hinkley_stat=ph_stat,
            pr_auc=pr_auc,
            pr_auc_ref=pr_ref,
            pr_auc_drop=pr_drop,
            mean_psi=dist_res["mean_psi"],
            max_psi=dist_res["max_psi"],
            score_psi=dist_res["score_psi"],
            ks_fraction=dist_res["ks_fraction"],
            ks_drifted_features=dist_res["ks_drifted_features"],
            severity_score=severity,
        )
        self.events.append(event)
        return event

    def acknowledge_adaptation(
        self,
        batch_id: int,
        X_new_ref: pd.DataFrame,
        scores_new_ref: Optional[np.ndarray] = None,
        post_adapt_pr_auc: Optional[float] = None,
    ) -> None:
        """Reset sequential accumulators and refresh reference window after retraining."""
        self.last_drift_batch = batch_id
        self.ph_monitor.reset()
        if post_adapt_pr_auc is not None:
            self.perf_monitor.reset(seed_score=post_adapt_pr_auc)
            self.ph_monitor.update(1.0 - float(post_adapt_pr_auc))
        else:
            self.perf_monitor.reset()
        self.dist_monitor.set_reference(X_new_ref, scores_new_ref)
