"""Adaptive Ensemble Learning Engine for Streaming Financial Fraud Detection.

Implements:
- Base learner factories: Logistic Regression, Random Forest, XGBoost, LightGBM, CatBoost.
- StaticEqualWeightEnsemble baseline (fixed 25% weights, no adaptation).
- AdaptiveFraudEnsemble combining RF, XGBoost, LightGBM, and CatBoost with:
  1. Dynamic performance-based weighting (sliding-window PR-AUC & F1 softmax).
  2. Drift-triggered selective retraining using ConceptDriftDetector (pure numpy/scipy).
  3. Ablation toggles (`enable_dynamic_weighting`, `enable_selective_retraining`) for E7.
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from src.drift_detector import ConceptDriftDetector, DriftEvent
from src.evaluator import compute_imbalance_metrics, find_optimal_f1_threshold
from src.preprocessing import TransactionPreprocessor

ENSEMBLE_BASE_MODELS: List[str] = [
    "random_forest",
    "xgboost",
    "lightgbm",
    "catboost",
]

ALL_COMPARED_MODELS: List[str] = [
    "logistic_regression",
    "random_forest",
    "xgboost",
    "lightgbm",
    "catboost",
    "static_equal_ensemble",
    "adaptive_ensemble",
]


def _compute_pos_weight(y: np.ndarray, max_weight: float = 22.0) -> float:
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0:
        return 1.0
    return float(min(max_weight, max(1.0, n_neg / n_pos)))


def build_base_model(
    model_name: str,
    y_train: np.ndarray,
    random_state: int = 42,
):
    """Instantiate a configured base classifier with laptop-friendly hyperparameters."""
    pos_weight = _compute_pos_weight(y_train)

    if model_name == "logistic_regression":
        return LogisticRegression(
            C=0.6,
            class_weight="balanced",
            max_iter=600,
            random_state=random_state,
        )
    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=110,
            max_depth=10,
            min_samples_leaf=4,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=random_state,
        )
    if model_name == "xgboost":
        return XGBClassifier(
            n_estimators=120,
            max_depth=5,
            learning_rate=0.075,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=2.0,
            scale_pos_weight=pos_weight,
            eval_metric="aucpr",
            tree_method="hist",
            n_jobs=-1,
            random_state=random_state,
        )
    if model_name == "lightgbm":
        return LGBMClassifier(
            n_estimators=120,
            max_depth=6,
            num_leaves=31,
            learning_rate=0.075,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=2.0,
            class_weight="balanced",
            n_jobs=-1,
            random_state=random_state,
            verbose=-1,
        )
    if model_name == "catboost":
        return CatBoostClassifier(
            iterations=130,
            depth=5,
            learning_rate=0.08,
            l2_leaf_reg=4.0,
            auto_class_weights="Balanced",
            random_seed=random_state,
            verbose=False,
            allow_writing_files=False,
            thread_count=-1,
        )
    raise ValueError(f"Unknown model_name: {model_name}")


def _fit_model_with_optional_weights(
    model, X: pd.DataFrame, y: np.ndarray, sample_weight: Optional[np.ndarray] = None
):
    """Fit a base estimator cleanly with optional recency/confidence sample weights."""
    if sample_weight is not None:
        model.fit(X, y, sample_weight=sample_weight)
    else:
        model.fit(X, y)
    return model


def _predict_pos_proba(model, X: pd.DataFrame) -> np.ndarray:
    proba = model.predict_proba(X)
    if proba.ndim == 2 and proba.shape[1] >= 2:
        return np.asarray(proba[:, 1], dtype=float)
    return np.asarray(proba.ravel(), dtype=float)


class StaticEqualWeightEnsemble:
    """Fixed 25%-each voting ensemble of (RF, XGBoost, LightGBM, CatBoost)."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.preprocessor = TransactionPreprocessor()
        self.models: Dict[str, object] = {}
        self.weights: Dict[str, float] = {m: 0.25 for m in ENSEMBLE_BASE_MODELS}
        self.threshold: float = 0.5
        self.model_thresholds: Dict[str, float] = {m: 0.5 for m in ENSEMBLE_BASE_MODELS}

    def fit(
        self,
        df_train: pd.DataFrame,
        y_train: np.ndarray,
        df_val: Optional[pd.DataFrame] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "StaticEqualWeightEnsemble":
        X_train = self.preprocessor.fit_transform(df_train)
        y_arr = np.asarray(y_train, dtype=int)

        for idx, m_name in enumerate(ENSEMBLE_BASE_MODELS):
            clf = build_base_model(m_name, y_arr, random_state=self.random_state + idx)
            clf.fit(X_train, y_arr)
            self.models[m_name] = clf

        # Calibrate static threshold once on validation (or training) window
        X_cal = self.preprocessor.transform(df_val) if df_val is not None else X_train
        y_cal = np.asarray(y_val, dtype=int) if y_val is not None else y_arr
        member_probs = {m: _predict_pos_proba(self.models[m], X_cal) for m in ENSEMBLE_BASE_MODELS}
        for m in ENSEMBLE_BASE_MODELS:
            self.model_thresholds[m] = find_optimal_f1_threshold(y_cal, member_probs[m])
        ens_prob = np.mean([member_probs[m] for m in ENSEMBLE_BASE_MODELS], axis=0)
        self.threshold = find_optimal_f1_threshold(y_cal, ens_prob)
        return self

    def predict_proba_all(self, df: pd.DataFrame) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        X = self.preprocessor.transform(df)
        member_probs = {m: _predict_pos_proba(self.models[m], X) for m in ENSEMBLE_BASE_MODELS}
        ens_prob = np.zeros(len(df), dtype=float)
        for m in ENSEMBLE_BASE_MODELS:
            ens_prob += self.weights[m] * member_probs[m]
        return np.clip(ens_prob, 0.0, 1.0), member_probs


class AdaptiveFraudEnsemble:
    """Adaptive Ensemble with Dynamic Performance-Based Weighting & Drift-Triggered Selective Retraining."""

    def __init__(
        self,
        random_state: int = 42,
        enable_dynamic_weighting: bool = True,
        enable_selective_retraining: bool = True,
        sliding_window_batches: int = 3,
        weight_temperature: float = 9.0,
        weight_momentum: float = 0.65,
        min_weight: float = 0.06,
        drift_detector: Optional[ConceptDriftDetector] = None,
    ) -> None:
        self.random_state = random_state
        self.enable_dynamic_weighting = enable_dynamic_weighting
        self.enable_selective_retraining = enable_selective_retraining
        self.sliding_window_batches = sliding_window_batches
        self.weight_temperature = weight_temperature
        self.weight_momentum = weight_momentum
        self.min_weight = min_weight

        self.preprocessor = TransactionPreprocessor()
        self.models: Dict[str, object] = {}
        self.weights: Dict[str, float] = {m: 0.25 for m in ENSEMBLE_BASE_MODELS}
        self.threshold: float = 0.5
        self.detector = drift_detector or ConceptDriftDetector()

        self.recent_perf_window: Dict[str, Deque[float]] = {
            m: deque(maxlen=3) for m in ENSEMBLE_BASE_MODELS
        }
        self.recent_batches: Deque[Tuple[pd.DataFrame, np.ndarray]] = deque(
            maxlen=sliding_window_batches
        )
        self.anchor_memory: Optional[Tuple[pd.DataFrame, np.ndarray]] = None
        self.weights_history: List[Dict] = []
        self.retrain_history: List[Dict] = []
        self._retrain_counter: int = 0

    def fit_initial(
        self,
        df_train: pd.DataFrame,
        y_train: np.ndarray,
        df_val: Optional[pd.DataFrame] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "AdaptiveFraudEnsemble":
        """Initial warm-start training on early stream batches."""
        X_train = self.preprocessor.fit_transform(df_train)
        y_arr = np.asarray(y_train, dtype=int)

        for idx, m_name in enumerate(ENSEMBLE_BASE_MODELS):
            clf = build_base_model(m_name, y_arr, random_state=self.random_state + idx)
            clf.fit(X_train, y_arr)
            self.models[m_name] = clf

        # Seed sliding buffer and small stratified anchor memory (prevents catastrophic forgetting)
        self.recent_batches.clear()
        self.recent_batches.append((df_train.copy(), y_arr.copy()))
        rng = np.random.default_rng(self.random_state)
        pos_idx = np.where(y_arr == 1)[0]
        neg_idx = np.where(y_arr == 0)[0]
        n_pos_keep = min(len(pos_idx), 35)
        n_neg_keep = min(len(neg_idx), 320)
        if n_pos_keep > 0 and n_neg_keep > 0:
            keep_idx = np.concatenate(
                [
                    rng.choice(pos_idx, size=n_pos_keep, replace=False),
                    rng.choice(neg_idx, size=n_neg_keep, replace=False),
                ]
            )
            self.anchor_memory = (df_train.iloc[keep_idx].copy(), y_arr[keep_idx].copy())
        if df_val is not None and y_val is not None:
            y_val_arr = np.asarray(y_val, dtype=int)
            self.recent_batches.append((df_val.copy(), y_val_arr.copy()))
            X_cal = self.preprocessor.transform(df_val)
            y_cal = y_val_arr
        else:
            X_cal = X_train
            y_cal = y_arr

        # Initialize weights & drift reference on validation/calibration slice
        member_probs = {m: _predict_pos_proba(self.models[m], X_cal) for m in ENSEMBLE_BASE_MODELS}
        member_scores: Dict[str, float] = {}
        for m in ENSEMBLE_BASE_MODELS:
            mt = compute_imbalance_metrics(y_cal, member_probs[m], threshold=0.5)
            comp = 0.72 * mt["pr_auc"] + 0.28 * mt["f1"]
            self.recent_perf_window[m].clear()
            self.recent_perf_window[m].append(comp)
            member_scores[m] = comp

        if self.enable_dynamic_weighting:
            self._update_weights_from_scores(member_scores, smooth=False)
        else:
            self.weights = {m: 0.25 for m in ENSEMBLE_BASE_MODELS}

        ens_prob = self._combine_probabilities(member_probs)
        self.threshold = find_optimal_f1_threshold(y_cal, ens_prob)
        init_metrics = compute_imbalance_metrics(y_cal, ens_prob, threshold=self.threshold)
        self.detector.initialize_reference(
            X_cal, scores_ref=ens_prob, initial_pr_auc=init_metrics["pr_auc"]
        )
        return self

    def _combine_probabilities(self, member_probs: Dict[str, np.ndarray]) -> np.ndarray:
        n = len(next(iter(member_probs.values())))
        out = np.zeros(n, dtype=float)
        for m in ENSEMBLE_BASE_MODELS:
            out += self.weights[m] * member_probs[m]
        return np.clip(out, 0.0, 1.0)

    def _update_weights_from_scores(
        self, scores: Dict[str, float], smooth: bool = True
    ) -> Dict[str, float]:
        """Update ensemble weights via temperature-scaled softmax with floor & momentum."""
        vals = np.array([scores[m] for m in ENSEMBLE_BASE_MODELS], dtype=float)
        shifted = self.weight_temperature * (vals - np.max(vals))
        exp_vals = np.exp(np.clip(shifted, -30.0, 0.0))
        raw_w = exp_vals / np.sum(exp_vals)

        # Enforce minimum floor to preserve diversity while decisively down-weighting poor models
        floored = np.maximum(raw_w, self.min_weight)
        target_w = floored / np.sum(floored)

        new_weights: Dict[str, float] = {}
        for idx, m in enumerate(ENSEMBLE_BASE_MODELS):
            if smooth:
                w = (1.0 - self.weight_momentum) * self.weights[m] + self.weight_momentum * float(
                    target_w[idx]
                )
            else:
                w = float(target_w[idx])
            new_weights[m] = w

        total = sum(new_weights.values())
        self.weights = {m: round(new_weights[m] / total, 6) for m in ENSEMBLE_BASE_MODELS}
        # Re-normalize exact sum to 1.0
        norm_sum = sum(self.weights.values())
        self.weights = {m: self.weights[m] / norm_sum for m in ENSEMBLE_BASE_MODELS}
        return dict(self.weights)

    def predict_proba_all(self, df: pd.DataFrame) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """Predict ensemble and per-model fraud probabilities for a transaction DataFrame."""
        X = self.preprocessor.transform(df)
        member_probs = {m: _predict_pos_proba(self.models[m], X) for m in ENSEMBLE_BASE_MODELS}
        ens_prob = self._combine_probabilities(member_probs)
        return ens_prob, member_probs

    def predict_single(self, tx_features: Dict[str, float]) -> Dict:
        """Score a single transaction dictionary for real-time API inference."""
        df_one = pd.DataFrame([tx_features])
        ens_prob, member_probs = self.predict_proba_all(df_one)
        score = float(ens_prob[0])

        if score >= max(0.70, self.threshold + 0.18):
            risk_tier = "CRITICAL"
        elif score >= self.threshold:
            risk_tier = "HIGH"
        elif score >= max(0.20, self.threshold * 0.55):
            risk_tier = "MEDIUM"
        else:
            risk_tier = "LOW"

        return {
            "ensemble_risk_score": round(score, 5),
            "risk_tier": risk_tier,
            "decision_threshold": round(float(self.threshold), 4),
            "flagged_for_review": bool(score >= self.threshold),
            "model_probabilities": {
                m: round(float(member_probs[m][0]), 5) for m in ENSEMBLE_BASE_MODELS
            },
            "model_weights": {m: round(float(self.weights[m]), 4) for m in ENSEMBLE_BASE_MODELS},
        }

    def _build_adaptation_window(
        self, severe_drift: bool
    ) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        """Assemble recent sliding-window training set with exponential recency weighting."""
        batches_list = list(self.recent_batches)
        if severe_drift and len(batches_list) >= 2:
            # Under abrupt regime shift, emphasize newest 2 batches so stale regime
            # patterns do not poison recovery.
            batches_list = batches_list[-2:]

        dfs: List[pd.DataFrame] = []
        ys: List[np.ndarray] = []
        weights_list: List[np.ndarray] = []

        n_win = len(batches_list)
        for i, (b_df, b_y) in enumerate(batches_list):
            dfs.append(b_df)
            ys.append(b_y)
            # Exponentially higher sample weight for the most recent batch
            decay_factor = 3.2 if severe_drift else 1.85
            w_val = decay_factor ** (i - (n_win - 1))
            weights_list.append(np.full(len(b_df), w_val, dtype=float))

        win_df = pd.concat(dfs, ignore_index=True)
        win_y = np.concatenate(ys)
        sample_w = np.concatenate(weights_list)

        # Blend compact anchor replay buffer at low weight to mitigate catastrophic forgetting
        if self.anchor_memory is not None:
            anc_df, anc_y = self.anchor_memory
            win_df = pd.concat([win_df, anc_df], ignore_index=True)
            win_y = np.concatenate([win_y, anc_y])
            anc_w = np.full(len(anc_df), 0.28 if severe_drift else 0.22, dtype=float)
            sample_w = np.concatenate([sample_w, anc_w])

        return win_df, win_y, sample_w

    def _selective_retrain(
        self,
        batch_id: int,
        event: DriftEvent,
        batch_member_pr_auc: Dict[str, float],
        df_latest: pd.DataFrame,
        y_latest_obs: np.ndarray,
    ) -> List[str]:
        """Selectively retrain lagging base learners (or full ensemble on severe shift)."""
        self._retrain_counter += 1
        severe_drift = bool(
            event.drift_detected
            and (event.pr_auc_drop >= 0.11 or event.severity_score >= 0.62)
        )

        # Rank models from lowest to highest recent performance
        ranked = sorted(ENSEMBLE_BASE_MODELS, key=lambda m: batch_member_pr_auc[m])

        if severe_drift:
            # Severe sudden drift: refit preprocessor + all models that dropped sharply
            models_to_retrain = list(ENSEMBLE_BASE_MODELS)
        elif event.drift_detected:
            # Moderate/gradual drift: selectively retrain bottom 3 underperforming learners
            models_to_retrain = ranked[:3]
        else:
            # Warning state: lightly retrain bottom 2 lagging learners while keeping top 2 stable
            models_to_retrain = ranked[:2]

        win_df, win_y, sample_w = self._build_adaptation_window(severe_drift=severe_drift)
        if len(np.unique(win_y)) < 2 or int(np.sum(win_y == 1)) < 5:
            return []

        # Refit preprocessor only when retraining all models so untransformed trees remain consistent
        if set(models_to_retrain) == set(ENSEMBLE_BASE_MODELS):
            X_win = self.preprocessor.fit_transform(win_df)
        else:
            X_win = self.preprocessor.transform(win_df)

        # Mild noise-aware sample down-weighting: dampen obvious label-noise outliers
        # on historical batches when not in severe sudden drift
        if not severe_drift:
            prior_probs, _ = self.predict_proba_all(win_df)
            # Down-weight extreme disagreement samples slightly (robust to 3% label noise)
            disagreement = np.abs(win_y - prior_probs)
            conf_weight = np.where(disagreement > 0.92, 0.45, 1.0)
            sample_w = sample_w * conf_weight

        for idx, m_name in enumerate(models_to_retrain):
            seed = self.random_state + self._retrain_counter * 17 + idx
            clf = build_base_model(m_name, win_y, random_state=seed)
            _fit_model_with_optional_weights(clf, X_win, win_y, sample_weight=sample_w)
            self.models[m_name] = clf

        # Recalibrate threshold conservatively (blending with 0.50 prevents in-sample overfitting)
        X_latest = self.preprocessor.transform(df_latest)
        ens_prob_post, member_probs_post = self.predict_proba_all(df_latest)
        raw_opt_thresh = find_optimal_f1_threshold(y_latest_obs, ens_prob_post)
        self.threshold = float(np.clip(0.55 * raw_opt_thresh + 0.45 * 0.50, 0.30, 0.72))

        # Update dynamic weights immediately after selective retraining so freshly adapted
        # models get promoted over stale un-retrained ones
        if self.enable_dynamic_weighting:
            post_scores: Dict[str, float] = {}
            for m in ENSEMBLE_BASE_MODELS:
                mt = compute_imbalance_metrics(
                    y_latest_obs, member_probs_post[m], threshold=self.threshold
                )
                post_scores[m] = 0.72 * mt["pr_auc"] + 0.28 * mt["f1"]
                self.recent_perf_window[m].clear()
                self.recent_perf_window[m].append(post_scores[m])
            self._update_weights_from_scores(post_scores, smooth=False)

        # Reset drift detector without seeding in-sample PR-AUC (avoids false alarms
        # on subsequent out-of-sample batches; baseline rebuilds naturally from next batches).
        if event.drift_detected:
            self.detector.acknowledge_adaptation(
                batch_id=batch_id,
                X_new_ref=X_latest,
                scores_new_ref=ens_prob_post,
                post_adapt_pr_auc=None,
            )

        self.retrain_history.append(
            {
                "batch_id": int(batch_id),
                "drift_type": event.drift_type,
                "severe_drift": severe_drift,
                "retrained_models": list(models_to_retrain),
                "window_samples": int(len(win_df)),
                "new_threshold": round(float(self.threshold), 4),
            }
        )
        return models_to_retrain

    def process_batch(
        self,
        batch_id: int,
        df_batch: pd.DataFrame,
        y_observed: np.ndarray,
        y_true: Optional[np.ndarray] = None,
    ) -> Dict:
        """Strictly causal prequential (test-then-adapt) processing of one batch.

        1. Predict on `df_batch` using current weights and models (zero leakage).
        2. Evaluate against `y_true` (for unbiased benchmark reporting) and
           `y_observed` (for realistic online monitoring & adaptation).
        3. Run drift detection -> dynamic reweighting -> selective retraining.
        """
        y_obs = np.asarray(y_observed, dtype=int)
        y_eval = np.asarray(y_true, dtype=int) if y_true is not None else y_obs

        # Record weights actually used to predict this batch
        weights_used = {m: round(float(self.weights[m]), 5) for m in ENSEMBLE_BASE_MODELS}

        # Step 1: Test first (causal prediction)
        ens_prob, member_probs = self.predict_proba_all(df_batch)
        eval_metrics = compute_imbalance_metrics(y_eval, ens_prob, threshold=self.threshold)
        obs_metrics = compute_imbalance_metrics(y_obs, ens_prob, threshold=self.threshold)

        member_eval_metrics: Dict[str, Dict] = {}
        member_obs_pr_auc: Dict[str, float] = {}
        member_obs_composite: Dict[str, float] = {}
        for m in ENSEMBLE_BASE_MODELS:
            member_eval_metrics[m] = compute_imbalance_metrics(
                y_eval, member_probs[m], threshold=self.threshold
            )
            mt_obs = compute_imbalance_metrics(
                y_obs, member_probs[m], threshold=self.threshold
            )
            member_obs_pr_auc[m] = mt_obs["pr_auc"]
            comp = 0.72 * mt_obs["pr_auc"] + 0.28 * mt_obs["f1"]
            self.recent_perf_window[m].append(comp)
            member_obs_composite[m] = float(np.mean(self.recent_perf_window[m]))

        # Step 2: Drift detection on transformed features + observed PR-AUC
        X_batch = self.preprocessor.transform(df_batch)
        drift_event = self.detector.update(
            batch_id=batch_id,
            X_batch=X_batch,
            pr_auc=obs_metrics["pr_auc"],
            y_prob=ens_prob,
        )

        # Step 3: Append batch to sliding memory buffer
        self.recent_batches.append((df_batch.copy(), y_obs.copy()))

        # Step 4: Dynamic performance-based weighting update
        if self.enable_dynamic_weighting:
            self._update_weights_from_scores(member_obs_composite, smooth=True)

        # Step 5: Drift-triggered selective retraining
        retrained_models: List[str] = []
        if self.enable_selective_retraining and (
            drift_event.drift_detected or drift_event.warning_detected
        ):
            retrained_models = self._selective_retrain(
                batch_id=batch_id,
                event=drift_event,
                batch_member_pr_auc=member_obs_pr_auc,
                df_latest=df_batch,
                y_latest_obs=y_obs,
            )

        weight_record = {
            "batch_id": int(batch_id),
            **weights_used,
            "post_batch_random_forest": round(float(self.weights["random_forest"]), 5),
            "post_batch_xgboost": round(float(self.weights["xgboost"]), 5),
            "post_batch_lightgbm": round(float(self.weights["lightgbm"]), 5),
            "post_batch_catboost": round(float(self.weights["catboost"]), 5),
            "drift_detected": bool(drift_event.drift_detected),
            "retrained_count": len(retrained_models),
        }
        self.weights_history.append(weight_record)

        return {
            "batch_id": int(batch_id),
            "metrics": eval_metrics,
            "observed_metrics": obs_metrics,
            "member_metrics": member_eval_metrics,
            "weights_used": weights_used,
            "weights_after": {m: round(float(self.weights[m]), 5) for m in ENSEMBLE_BASE_MODELS},
            "drift_event": drift_event.to_dict(),
            "retrained_models": retrained_models,
            "y_prob": ens_prob,
        }
