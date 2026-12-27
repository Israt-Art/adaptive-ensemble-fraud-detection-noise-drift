"""Controlled Synthetic Financial Transaction Stream Benchmark Generator.

Generates reproducible sequential financial transaction streams with realistic
class imbalance (~2.5% fraud), controllable missingness, Gaussian/outlier
feature corruption, label noise, and both sudden and gradual concept drift.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

DOMAIN_FEATURES: List[str] = [
    "transaction_amount",
    "time_since_last_tx",
    "tx_frequency_1h",
    "tx_frequency_24h",
    "distance_from_home",
    "merchant_risk_score",
    "device_trust_score",
    "is_foreign_tx",
    "is_high_risk_country",
    "account_age_days",
    "amount_to_avg_ratio",
]

BINARY_FEATURES: List[str] = ["is_foreign_tx", "is_high_risk_country"]
CONTINUOUS_FEATURES: List[str] = [
    f for f in DOMAIN_FEATURES if f not in BINARY_FEATURES
]


@dataclass
class StreamConfig:
    """Configuration for synthetic financial transaction stream generation."""

    n_samples: int = 25000
    n_batches: int = 20
    fraud_rate: float = 0.026
    random_state: int = 42
    enable_sudden_drift: bool = False
    sudden_drift_batch: int = 7
    enable_gradual_drift: bool = False
    gradual_drift_start_batch: int = 13
    gradual_drift_end_batch: int = 19
    missing_rate: float = 0.0
    feature_noise_std: float = 0.0
    outlier_rate: float = 0.0
    label_noise_rate: float = 0.0


def _sample_legitimate(
    n: int, rng: np.random.Generator, gradual_alpha: float = 0.0
) -> Dict[str, np.ndarray]:
    """Generate legitimate transaction feature distributions.

    Under gradual drift, mild background covariate drift occurs (e.g., slight
    seasonal growth in transaction amounts and online/mobile velocity).
    """
    amount_shift = 1.0 + 0.22 * gradual_alpha
    tx_amount = np.clip(
        rng.lognormal(mean=4.05, sigma=0.85, size=n) * amount_shift, 1.5, 4500.0
    )
    user_avg = np.clip(
        tx_amount / rng.lognormal(mean=0.0, sigma=0.35, size=n), 8.0, 2500.0
    )
    amount_to_avg_ratio = np.clip(tx_amount / user_avg, 0.08, 6.0)

    time_since_last_tx = np.clip(
        rng.exponential(scale=7200.0, size=n) * (1.0 - 0.15 * gradual_alpha),
        45.0,
        172800.0,
    )
    tx_frequency_1h = np.clip(
        rng.poisson(lam=1.15 + 0.35 * gradual_alpha, size=n), 0, 12
    ).astype(float)
    tx_frequency_24h = np.clip(
        tx_frequency_1h + rng.poisson(lam=3.8 + 1.0 * gradual_alpha, size=n),
        1,
        45,
    ).astype(float)

    distance_from_home = np.clip(
        rng.exponential(scale=18.0 + 8.0 * gradual_alpha, size=n), 0.1, 650.0
    )
    merchant_risk_score = np.clip(
        rng.beta(a=1.9, b=6.2, size=n) + 0.04 * gradual_alpha, 0.01, 0.98
    )
    device_trust_score = np.clip(
        rng.beta(a=6.8, b=1.7, size=n) - 0.03 * gradual_alpha, 0.05, 0.99
    )

    is_foreign_tx = (rng.random(n) < (0.07 + 0.03 * gradual_alpha)).astype(float)
    high_risk_prob = np.where(is_foreign_tx > 0.5, 0.14, 0.015)
    is_high_risk_country = (rng.random(n) < high_risk_prob).astype(float)

    account_age_days = np.clip(
        rng.gamma(shape=2.6, scale=280.0, size=n), 7.0, 3650.0
    )

    # Inject a small fraction (~2%) of legitimate edge cases (travelers, big purchases)
    # so the decision boundary remains realistic rather than trivially separable.
    edge_mask = rng.random(n) < 0.022
    n_edge = int(edge_mask.sum())
    if n_edge > 0:
        tx_amount[edge_mask] = rng.uniform(450.0, 2200.0, size=n_edge)
        amount_to_avg_ratio[edge_mask] = rng.uniform(2.5, 6.2, size=n_edge)
        distance_from_home[edge_mask] = rng.uniform(120.0, 1500.0, size=n_edge)
        is_foreign_tx[edge_mask] = (rng.random(n_edge) < 0.65).astype(float)
        merchant_risk_score[edge_mask] = rng.uniform(0.35, 0.72, size=n_edge)

    return {
        "transaction_amount": tx_amount,
        "time_since_last_tx": time_since_last_tx,
        "tx_frequency_1h": tx_frequency_1h,
        "tx_frequency_24h": tx_frequency_24h,
        "distance_from_home": distance_from_home,
        "merchant_risk_score": merchant_risk_score,
        "device_trust_score": device_trust_score,
        "is_foreign_tx": is_foreign_tx,
        "is_high_risk_country": is_high_risk_country,
        "account_age_days": account_age_days,
        "amount_to_avg_ratio": amount_to_avg_ratio,
    }


def _sample_fraud_classic(n: int, rng: np.random.Generator) -> Dict[str, np.ndarray]:
    """Regime A: Classic high-value foreign / distant fraudulent transactions."""
    tx_amount = np.clip(rng.lognormal(mean=6.45, sigma=0.68, size=n), 140.0, 9500.0)
    amount_to_avg_ratio = np.clip(rng.normal(loc=4.8, scale=1.55, size=n), 1.4, 12.0)

    time_since_last_tx = np.clip(rng.exponential(scale=1800.0, size=n), 30.0, 40000.0)
    tx_frequency_1h = np.clip(rng.poisson(lam=2.1, size=n), 0, 10).astype(float)
    tx_frequency_24h = np.clip(
        tx_frequency_1h + rng.poisson(lam=4.6, size=n), 1, 30
    ).astype(float)

    distance_from_home = np.clip(rng.lognormal(mean=5.8, sigma=0.85, size=n), 40.0, 6500.0)
    merchant_risk_score = np.clip(rng.beta(a=5.4, b=2.1, size=n), 0.18, 0.99)
    device_trust_score = np.clip(rng.beta(a=1.8, b=5.2, size=n), 0.01, 0.85)

    is_foreign_tx = (rng.random(n) < 0.72).astype(float)
    is_high_risk_country = (
        rng.random(n) < np.where(is_foreign_tx > 0.5, 0.62, 0.18)
    ).astype(float)
    account_age_days = np.clip(rng.gamma(shape=1.5, scale=190.0, size=n), 2.0, 2500.0)

    return {
        "transaction_amount": tx_amount,
        "time_since_last_tx": time_since_last_tx,
        "tx_frequency_1h": tx_frequency_1h,
        "tx_frequency_24h": tx_frequency_24h,
        "distance_from_home": distance_from_home,
        "merchant_risk_score": merchant_risk_score,
        "device_trust_score": device_trust_score,
        "is_foreign_tx": is_foreign_tx,
        "is_high_risk_country": is_high_risk_country,
        "account_age_days": account_age_days,
        "amount_to_avg_ratio": amount_to_avg_ratio,
    }


def _sample_fraud_micro_smurfing(
    n: int, rng: np.random.Generator
) -> Dict[str, np.ndarray]:
    """Regime B (Sudden Drift): Rapid domestic micro-transaction smurfing.

    Deliberately inverts classic fraud indicators (low amount, domestic,
    normal distance) while manifesting via extreme transaction burst velocity,
    very short inter-transaction time, and moderately compromised devices.
    """
    tx_amount = np.clip(rng.lognormal(mean=2.75, sigma=0.55, size=n), 2.0, 95.0)
    amount_to_avg_ratio = np.clip(rng.normal(loc=0.38, scale=0.18, size=n), 0.05, 1.25)

    time_since_last_tx = np.clip(rng.exponential(scale=55.0, size=n), 3.0, 420.0)
    tx_frequency_1h = np.clip(rng.poisson(lam=9.5, size=n) + 3, 4, 28).astype(float)
    tx_frequency_24h = np.clip(
        tx_frequency_1h + rng.poisson(lam=14.0, size=n), 6, 70
    ).astype(float)

    distance_from_home = np.clip(rng.exponential(scale=22.0, size=n), 0.2, 220.0)
    merchant_risk_score = np.clip(rng.beta(a=2.8, b=3.8, size=n), 0.08, 0.85)
    device_trust_score = np.clip(rng.beta(a=3.5, b=3.2, size=n), 0.12, 0.90)

    is_foreign_tx = (rng.random(n) < 0.11).astype(float)
    is_high_risk_country = (rng.random(n) < 0.04).astype(float)
    account_age_days = np.clip(rng.gamma(shape=1.4, scale=95.0, size=n), 1.0, 1200.0)

    return {
        "transaction_amount": tx_amount,
        "time_since_last_tx": time_since_last_tx,
        "tx_frequency_1h": tx_frequency_1h,
        "tx_frequency_24h": tx_frequency_24h,
        "distance_from_home": distance_from_home,
        "merchant_risk_score": merchant_risk_score,
        "device_trust_score": device_trust_score,
        "is_foreign_tx": is_foreign_tx,
        "is_high_risk_country": is_high_risk_country,
        "account_age_days": account_age_days,
        "amount_to_avg_ratio": amount_to_avg_ratio,
    }


def _sample_fraud_spoofed_ato(
    n: int, rng: np.random.Generator
) -> Dict[str, np.ndarray]:
    """Regime C (Gradual Drift target): Account takeover with spoofed trusted devices
    and compromised reputable merchants."""
    tx_amount = np.clip(rng.lognormal(mean=5.45, sigma=0.55, size=n), 75.0, 3200.0)
    amount_to_avg_ratio = np.clip(rng.normal(loc=3.2, scale=0.95, size=n), 1.1, 8.0)

    time_since_last_tx = np.clip(rng.exponential(scale=260.0, size=n), 10.0, 3500.0)
    tx_frequency_1h = np.clip(rng.poisson(lam=5.6, size=n) + 1, 2, 20).astype(float)
    tx_frequency_24h = np.clip(
        tx_frequency_1h + rng.poisson(lam=8.5, size=n), 4, 55
    ).astype(float)

    distance_from_home = np.clip(rng.exponential(scale=65.0, size=n), 1.0, 900.0)
    # Reputable merchants & spoofed high device trust invert classic risk scores
    merchant_risk_score = np.clip(rng.beta(a=2.1, b=5.4, size=n), 0.04, 0.65)
    device_trust_score = np.clip(rng.beta(a=6.2, b=1.9, size=n), 0.35, 0.98)

    is_foreign_tx = (rng.random(n) < 0.25).astype(float)
    is_high_risk_country = (rng.random(n) < 0.08).astype(float)
    account_age_days = np.clip(rng.gamma(shape=1.1, scale=65.0, size=n), 1.0, 750.0)

    return {
        "transaction_amount": tx_amount,
        "time_since_last_tx": time_since_last_tx,
        "tx_frequency_1h": tx_frequency_1h,
        "tx_frequency_24h": tx_frequency_24h,
        "distance_from_home": distance_from_home,
        "merchant_risk_score": merchant_risk_score,
        "device_trust_score": device_trust_score,
        "is_foreign_tx": is_foreign_tx,
        "is_high_risk_country": is_high_risk_country,
        "account_age_days": account_age_days,
        "amount_to_avg_ratio": amount_to_avg_ratio,
    }


def _blend_samples(
    n: int,
    rng: np.random.Generator,
    sampler_a,
    sampler_b,
    prob_b: float,
) -> Dict[str, np.ndarray]:
    """Mix two fraud sub-regimes at transaction level with probability `prob_b`."""
    if prob_b <= 0.0:
        return sampler_a(n, rng)
    if prob_b >= 1.0:
        return sampler_b(n, rng)

    use_b = rng.random(n) < prob_b
    n_b = int(use_b.sum())
    n_a = n - n_b

    out: Dict[str, np.ndarray] = {col: np.empty(n, dtype=float) for col in DOMAIN_FEATURES}
    if n_a > 0:
        sa = sampler_a(n_a, rng)
        for col in DOMAIN_FEATURES:
            out[col][~use_b] = sa[col]
    if n_b > 0:
        sb = sampler_b(n_b, rng)
        for col in DOMAIN_FEATURES:
            out[col][use_b] = sb[col]
    return out


def inject_missing_values(
    df: pd.DataFrame,
    missing_rate: float,
    rng: np.random.Generator,
    feature_cols: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Inject controlled missingness (MCAR + mild MAR) across domain features."""
    if missing_rate <= 0.0:
        return df.copy()

    out = df.copy()
    cols = feature_cols or DOMAIN_FEATURES
    n = len(out)
    for col in cols:
        # 80% MCAR + 20% MAR correlated with higher transaction amounts
        mcar_mask = rng.random(n) < (missing_rate * 0.85)
        mar_weight = np.where(
            out["transaction_amount"].fillna(0) > out["transaction_amount"].median(),
            missing_rate * 0.25,
            missing_rate * 0.08,
        )
        mar_mask = rng.random(n) < mar_weight
        mask = mcar_mask | mar_mask
        out.loc[mask, col] = np.nan
    return out


def inject_feature_noise(
    df: pd.DataFrame,
    noise_std_scale: float,
    outlier_rate: float,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Inject Gaussian feature corruption and heavy-tailed sensor/logging outliers."""
    if noise_std_scale <= 0.0 and outlier_rate <= 0.0:
        return df.copy()

    out = df.copy()
    n = len(out)

    if noise_std_scale > 0.0:
        for col in CONTINUOUS_FEATURES:
            vals = out[col].to_numpy(dtype=float, copy=True)
            valid = ~np.isnan(vals)
            std = float(np.nanstd(vals)) if valid.any() else 1.0
            noise = rng.normal(0.0, noise_std_scale * std, size=n)
            vals[valid] = vals[valid] + noise[valid]
            if col in ("merchant_risk_score", "device_trust_score"):
                vals[valid] = np.clip(vals[valid], 0.0, 1.0)
            else:
                vals[valid] = np.clip(vals[valid], 0.0, None)
            out[col] = vals

        # Small bit-flip noise on binary indicator flags
        flip_prob = min(0.05, noise_std_scale * 0.12)
        for col in BINARY_FEATURES:
            vals = out[col].to_numpy(dtype=float, copy=True)
            valid = ~np.isnan(vals)
            flips = valid & (rng.random(n) < flip_prob)
            vals[flips] = 1.0 - vals[flips]
            out[col] = vals

    if outlier_rate > 0.0:
        outlier_cols = [
            "transaction_amount",
            "distance_from_home",
            "tx_frequency_1h",
            "amount_to_avg_ratio",
        ]
        for col in outlier_cols:
            vals = out[col].to_numpy(dtype=float, copy=True)
            valid = ~np.isnan(vals)
            mask = valid & (rng.random(n) < outlier_rate)
            n_out = int(mask.sum())
            if n_out > 0:
                multipliers = rng.uniform(3.5, 8.5, size=n_out)
                vals[mask] = vals[mask] * multipliers + rng.uniform(5.0, 25.0, size=n_out)
            out[col] = vals

    return out


def inject_label_noise(
    df: pd.DataFrame,
    label_noise_rate: float,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Inject realistic observed label noise while retaining true ground truth.

    Preserves `true_is_fraud` for clean evaluation and corrupts observed
    `is_fraud` (combining missed frauds / false negatives and false alarms).
    """
    out = df.copy()
    if "true_is_fraud" not in out.columns:
        out["true_is_fraud"] = out["is_fraud"].astype(int)

    if label_noise_rate <= 0.0:
        return out

    y_obs = out["is_fraud"].to_numpy(dtype=int, copy=True)
    n = len(y_obs)
    # Symmetric flip probability calibrated to overall `label_noise_rate`
    # while keeping fraud rate realistic (flip ~20% of frauds to 0, and
    # ~label_noise_rate*0.85 of legit to 1)
    fraud_idx = np.where(y_obs == 1)[0]
    legit_idx = np.where(y_obs == 0)[0]

    n_flip_fraud = min(len(fraud_idx), int(round(len(fraud_idx) * min(0.30, label_noise_rate * 5.0))))
    n_flip_legit = min(len(legit_idx), max(1, int(round(n * label_noise_rate)) - n_flip_fraud))

    if n_flip_fraud > 0:
        chosen_f = rng.choice(fraud_idx, size=n_flip_fraud, replace=False)
        y_obs[chosen_f] = 0
    if n_flip_legit > 0:
        chosen_l = rng.choice(legit_idx, size=n_flip_legit, replace=False)
        y_obs[chosen_l] = 1

    out["is_fraud"] = y_obs
    return out


def generate_transaction_stream(config: StreamConfig) -> Tuple[pd.DataFrame, Dict]:
    """Generate a full sequential financial transaction stream DataFrame and metadata."""
    rng = np.random.default_rng(config.random_state)
    batch_sizes = np.full(config.n_batches, config.n_samples // config.n_batches, dtype=int)
    batch_sizes[: config.n_samples % config.n_batches] += 1

    start_time = datetime(2025, 1, 1, 0, 0, 0)
    current_time = start_time
    tx_counter = 1

    batch_frames: List[pd.DataFrame] = []
    drift_schedule: List[Dict] = []

    for b in range(config.n_batches):
        n_b = int(batch_sizes[b])
        n_fraud = max(6, int(round(n_b * config.fraud_rate)))
        n_legit = n_b - n_fraud

        # Compute gradual drift progress alpha in [0, 1]
        if config.enable_gradual_drift and b >= config.gradual_drift_start_batch:
            denom = max(1, config.gradual_drift_end_batch - config.gradual_drift_start_batch)
            gradual_alpha = float(
                np.clip((b - config.gradual_drift_start_batch) / denom, 0.0, 1.0)
            )
        else:
            gradual_alpha = 0.0

        # Determine active fraud regime
        regime = "classic"
        if config.enable_sudden_drift and b >= config.sudden_drift_batch:
            if config.enable_gradual_drift and b >= config.gradual_drift_start_batch:
                regime = f"gradual_ato_{gradual_alpha:.2f}"
                fraud_feats = _blend_samples(
                    n_fraud,
                    rng,
                    _sample_fraud_micro_smurfing,
                    _sample_fraud_spoofed_ato,
                    prob_b=gradual_alpha,
                )
            else:
                regime = "sudden_micro_smurfing"
                # 90% micro-smurfing + 10% residual classic fraud
                fraud_feats = _blend_samples(
                    n_fraud,
                    rng,
                    _sample_fraud_classic,
                    _sample_fraud_micro_smurfing,
                    prob_b=0.90,
                )
        elif config.enable_gradual_drift and b >= config.gradual_drift_start_batch:
            regime = f"gradual_ato_{gradual_alpha:.2f}"
            fraud_feats = _blend_samples(
                n_fraud,
                rng,
                _sample_fraud_classic,
                _sample_fraud_spoofed_ato,
                prob_b=gradual_alpha,
            )
        else:
            fraud_feats = _sample_fraud_classic(n_fraud, rng)

        legit_feats = _sample_legitimate(n_legit, rng, gradual_alpha=gradual_alpha)

        # Combine and shuffle within batch (preserving batch temporal ordering)
        combined: Dict[str, np.ndarray] = {}
        for col in DOMAIN_FEATURES:
            combined[col] = np.concatenate([legit_feats[col], fraud_feats[col]])
        y_true = np.concatenate([np.zeros(n_legit, dtype=int), np.ones(n_fraud, dtype=int)])

        perm = rng.permutation(n_b)
        for col in DOMAIN_FEATURES:
            combined[col] = np.round(combined[col][perm], 4)
        y_true = y_true[perm]

        # Sequential timestamps within the batch (~30-90s apart)
        deltas = rng.integers(25, 95, size=n_b)
        timestamps = []
        tx_ids = []
        for dt in deltas:
            current_time += timedelta(seconds=int(dt))
            timestamps.append(current_time.isoformat())
            tx_ids.append(f"TX-{tx_counter:06d}")
            tx_counter += 1

        batch_df = pd.DataFrame(combined)
        batch_df.insert(0, "tx_id", tx_ids)
        batch_df.insert(1, "timestamp", timestamps)
        batch_df.insert(2, "batch_id", b)
        batch_df["is_fraud"] = y_true
        batch_df["true_is_fraud"] = y_true

        batch_frames.append(batch_df)
        drift_schedule.append(
            {
                "batch_id": b,
                "n_samples": n_b,
                "n_fraud": n_fraud,
                "regime": regime,
                "gradual_alpha": round(gradual_alpha, 3),
                "is_sudden_drift_point": bool(
                    config.enable_sudden_drift and b == config.sudden_drift_batch
                ),
                "is_gradual_drift_phase": bool(
                    config.enable_gradual_drift and b >= config.gradual_drift_start_batch
                ),
            }
        )

    full_df = pd.concat(batch_frames, ignore_index=True)

    # Apply configured data corruption layers
    if config.feature_noise_std > 0.0 or config.outlier_rate > 0.0:
        full_df = inject_feature_noise(
            full_df,
            noise_std_scale=config.feature_noise_std,
            outlier_rate=config.outlier_rate,
            rng=rng,
        )
    if config.missing_rate > 0.0:
        full_df = inject_missing_values(full_df, missing_rate=config.missing_rate, rng=rng)
    if config.label_noise_rate > 0.0:
        full_df = inject_label_noise(full_df, label_noise_rate=config.label_noise_rate, rng=rng)

    metadata = {
        "n_samples": int(len(full_df)),
        "n_batches": int(config.n_batches),
        "observed_fraud_rate": round(float(full_df["is_fraud"].mean()), 5),
        "true_fraud_rate": round(float(full_df["true_is_fraud"].mean()), 5),
        "missing_fraction": round(float(full_df[DOMAIN_FEATURES].isna().mean().mean()), 5),
        "config": config.__dict__,
        "drift_schedule": drift_schedule,
    }
    return full_df, metadata


def build_scenario_config(
    scenario: str, scale: str = "default", random_state: int = 42
) -> StreamConfig:
    """Create canonical StreamConfig presets for Experiments E1–E5."""
    n_samples = 50000 if scale == "full" else 25000
    n_batches = 20

    if scenario == "E1_clean":
        return StreamConfig(
            n_samples=n_samples, n_batches=n_batches, random_state=random_state
        )
    if scenario == "E2_missing_10":
        return StreamConfig(
            n_samples=n_samples,
            n_batches=n_batches,
            random_state=random_state,
            missing_rate=0.10,
        )
    if scenario == "E2_missing_20":
        return StreamConfig(
            n_samples=n_samples,
            n_batches=n_batches,
            random_state=random_state,
            missing_rate=0.20,
        )
    if scenario == "E2_missing_30":
        return StreamConfig(
            n_samples=n_samples,
            n_batches=n_batches,
            random_state=random_state,
            missing_rate=0.30,
        )
    if scenario == "E3_noise":
        return StreamConfig(
            n_samples=n_samples,
            n_batches=n_batches,
            random_state=random_state,
            feature_noise_std=0.28,
            outlier_rate=0.04,
            label_noise_rate=0.03,
        )
    if scenario == "E4_drift":
        return StreamConfig(
            n_samples=n_samples,
            n_batches=n_batches,
            random_state=random_state,
            enable_sudden_drift=True,
            sudden_drift_batch=7,
            enable_gradual_drift=True,
            gradual_drift_start_batch=13,
            gradual_drift_end_batch=19,
        )
    if scenario == "E5_combined":
        return StreamConfig(
            n_samples=n_samples,
            n_batches=n_batches,
            random_state=random_state,
            enable_sudden_drift=True,
            sudden_drift_batch=7,
            enable_gradual_drift=True,
            gradual_drift_start_batch=13,
            gradual_drift_end_batch=19,
            missing_rate=0.15,
            feature_noise_std=0.20,
            outlier_rate=0.03,
            label_noise_rate=0.025,
        )
    raise ValueError(f"Unknown scenario: {scenario}")


def get_preset_samples() -> Dict[str, Dict[str, float]]:
    """Return realistic reference samples for the interactive fraud tester UI."""
    return {
        "normal": {
            "transaction_amount": 54.80,
            "time_since_last_tx": 6420.0,
            "tx_frequency_1h": 1.0,
            "tx_frequency_24h": 4.0,
            "distance_from_home": 8.4,
            "merchant_risk_score": 0.14,
            "device_trust_score": 0.89,
            "is_foreign_tx": 0.0,
            "is_high_risk_country": 0.0,
            "account_age_days": 845.0,
            "amount_to_avg_ratio": 0.96,
        },
        "classic_fraud": {
            "transaction_amount": 1840.00,
            "time_since_last_tx": 520.0,
            "tx_frequency_1h": 2.0,
            "tx_frequency_24h": 6.0,
            "distance_from_home": 1480.0,
            "merchant_risk_score": 0.84,
            "device_trust_score": 0.16,
            "is_foreign_tx": 1.0,
            "is_high_risk_country": 1.0,
            "account_age_days": 110.0,
            "amount_to_avg_ratio": 6.40,
        },
        "drifted_micro_fraud": {
            "transaction_amount": 14.25,
            "time_since_last_tx": 19.0,
            "tx_frequency_1h": 14.0,
            "tx_frequency_24h": 31.0,
            "distance_from_home": 12.0,
            "merchant_risk_score": 0.42,
            "device_trust_score": 0.51,
            "is_foreign_tx": 0.0,
            "is_high_risk_country": 0.0,
            "account_age_days": 42.0,
            "amount_to_avg_ratio": 0.24,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate controlled synthetic financial transaction streams."
    )
    parser.add_argument(
        "--scale",
        choices=["default", "full"],
        default="default",
        help="default=25,000 transactions; full=50,000 transactions.",
    )
    parser.add_argument(
        "--scenario",
        choices=[
            "E1_clean",
            "E2_missing_10",
            "E2_missing_20",
            "E2_missing_30",
            "E3_noise",
            "E4_drift",
            "E5_combined",
        ],
        default="E5_combined",
        help="Benchmark scenario preset to generate.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--output",
        type=str,
        default="data/raw/synthetic_stream_e5.csv",
        help="Output CSV path.",
    )
    args = parser.parse_args()

    cfg = build_scenario_config(args.scenario, scale=args.scale, random_state=args.seed)
    df, meta = generate_transaction_stream(cfg)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(
        f"Saved {meta['n_samples']} transactions ({meta['n_batches']} batches) "
        f"for {args.scenario} to {out_path} | true_fraud_rate={meta['true_fraud_rate']:.4f}, "
        f"missing={meta['missing_fraction']:.4f}"
    )


if __name__ == "__main__":
    main()
