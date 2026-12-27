"""Data preprocessing, robust feature engineering, and generic CSV stream adapter.

Handles missing value imputation, outlier-resistant clipping, domain feature
engineering, robust scaling, and generic tabular transaction CSV loading
(including PaySim-style schemas).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler

from src.data_simulator import BINARY_FEATURES, CONTINUOUS_FEATURES, DOMAIN_FEATURES

ENGINEERED_FEATURES: List[str] = [
    "missing_feature_count",
    "log_tx_amount",
    "log_time_since_last",
    "tx_velocity_ratio",
    "amount_per_freq_1h",
    "risk_trust_gap",
    "foreign_high_risk_flag",
]

ALL_MODEL_FEATURES: List[str] = DOMAIN_FEATURES + ENGINEERED_FEATURES


class TransactionPreprocessor:
    """Leak-free, noise-robust preprocessor for sequential fraud streams.

    - Preserves missingness signal via `missing_feature_count`.
    - Imputes continuous features with training-window medians and binary
      indicators with training-window modes.
    - Winsorizes heavy-tailed outlier corruption using learned [0.5%, 99.5%]
      quantile bounds before feature engineering and RobustScaler normalization.
    """

    def __init__(self, clip_quantiles: Tuple[float, float] = (0.005, 0.995)) -> None:
        self.clip_quantiles = clip_quantiles
        self.cont_imputer = SimpleImputer(strategy="median")
        self.bin_imputer = SimpleImputer(strategy="most_frequent")
        self.scaler = RobustScaler()
        self.clip_bounds_: Dict[str, Tuple[float, float]] = {}
        self.is_fitted_: bool = False

    def _validate_input(self, df: pd.DataFrame) -> pd.DataFrame:
        missing_cols = [c for c in DOMAIN_FEATURES if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Input DataFrame missing required columns: {missing_cols}")
        return df[DOMAIN_FEATURES].copy()

    def _add_engineered_features(
        self, df_imputed: pd.DataFrame, missing_counts: np.ndarray
    ) -> pd.DataFrame:
        out = df_imputed.copy()
        out["missing_feature_count"] = missing_counts.astype(float)
        out["log_tx_amount"] = np.log1p(np.clip(out["transaction_amount"], 0.0, None))
        out["log_time_since_last"] = np.log1p(
            np.clip(out["time_since_last_tx"], 0.0, None)
        )
        hourly_baseline = out["tx_frequency_24h"] / 24.0 + 0.1
        out["tx_velocity_ratio"] = np.clip(
            out["tx_frequency_1h"] / hourly_baseline, 0.0, 50.0
        )
        out["amount_per_freq_1h"] = np.clip(
            out["transaction_amount"] / (out["tx_frequency_1h"] + 1.0), 0.0, 10000.0
        )
        out["risk_trust_gap"] = out["merchant_risk_score"] - out["device_trust_score"]
        out["foreign_high_risk_flag"] = (
            out["is_foreign_tx"] * out["is_high_risk_country"]
        )
        return out[ALL_MODEL_FEATURES]

    def fit(self, df: pd.DataFrame) -> "TransactionPreprocessor":
        raw = self._validate_input(df)
        missing_counts = raw.isna().sum(axis=1).to_numpy(dtype=float)

        cont_vals = self.cont_imputer.fit_transform(raw[CONTINUOUS_FEATURES])
        bin_vals = self.bin_imputer.fit_transform(raw[BINARY_FEATURES])

        imputed = pd.DataFrame(
            cont_vals, columns=CONTINUOUS_FEATURES, index=raw.index
        )
        for i, col in enumerate(BINARY_FEATURES):
            imputed[col] = np.clip(np.round(bin_vals[:, i]), 0.0, 1.0)

        # Learn robust winsorization bounds for continuous columns
        self.clip_bounds_ = {}
        q_low, q_high = self.clip_quantiles
        for col in CONTINUOUS_FEATURES:
            lo = float(np.quantile(imputed[col], q_low))
            hi = float(np.quantile(imputed[col], q_high))
            if hi <= lo:
                hi = lo + 1.0
            self.clip_bounds_[col] = (lo, hi)
            imputed[col] = np.clip(imputed[col], lo, hi)

        engineered = self._add_engineered_features(imputed, missing_counts)
        self.scaler.fit(engineered)
        self.is_fitted_ = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.is_fitted_:
            raise RuntimeError("TransactionPreprocessor must be fitted before transform().")

        raw = self._validate_input(df)
        missing_counts = raw.isna().sum(axis=1).to_numpy(dtype=float)

        cont_vals = self.cont_imputer.transform(raw[CONTINUOUS_FEATURES])
        bin_vals = self.bin_imputer.transform(raw[BINARY_FEATURES])

        imputed = pd.DataFrame(
            cont_vals, columns=CONTINUOUS_FEATURES, index=raw.index
        )
        for i, col in enumerate(BINARY_FEATURES):
            imputed[col] = np.clip(np.round(bin_vals[:, i]), 0.0, 1.0)

        for col in CONTINUOUS_FEATURES:
            lo, hi = self.clip_bounds_[col]
            imputed[col] = np.clip(imputed[col], lo, hi)

        engineered = self._add_engineered_features(imputed, missing_counts)
        scaled = self.scaler.transform(engineered)
        return pd.DataFrame(scaled, columns=ALL_MODEL_FEATURES, index=raw.index)

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)


def load_generic_transaction_csv(
    filepath: str | Path,
    n_batches: int = 20,
    column_mapping: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    """Generic CSV Adapter for external tabular financial transaction streams.

    Supports:
    1. Native benchmark schema (contains all 11 DOMAIN_FEATURES + `is_fraud`).
    2. PaySim-style tabular transaction schemas (`step`, `type`, `amount`,
       `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`,
       `isFraud`), deriving compatible domain features cleanly.
    3. Custom schemas via `column_mapping` (`{target_domain_col: source_col}`).
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")

    raw = pd.read_csv(path)
    if column_mapping:
        inv_map = {src: dst for dst, src in column_mapping.items() if src in raw.columns}
        raw = raw.rename(columns=inv_map)

    # Case 1: Native schema already present
    if all(col in raw.columns for col in DOMAIN_FEATURES):
        df = raw.copy()
        if "is_fraud" not in df.columns and "isFraud" in df.columns:
            df["is_fraud"] = df["isFraud"].astype(int)
        if "true_is_fraud" not in df.columns and "is_fraud" in df.columns:
            df["true_is_fraud"] = df["is_fraud"].astype(int)
        if "batch_id" not in df.columns:
            df["batch_id"] = np.floor(
                np.linspace(0, n_batches - 1e-9, len(df))
            ).astype(int)
        if "tx_id" not in df.columns:
            df["tx_id"] = [f"TX-{i+1:06d}" for i in range(len(df))]
        return df

    # Case 2: PaySim-style tabular schema adapter
    paysim_required = {"amount", "oldbalanceOrg", "newbalanceOrig"}
    if paysim_required.issubset(raw.columns):
        n = len(raw)
        step = raw["step"].to_numpy(dtype=float) if "step" in raw.columns else np.arange(n, dtype=float)
        amount = raw["amount"].to_numpy(dtype=float)
        old_org = raw["oldbalanceOrg"].to_numpy(dtype=float)
        new_org = raw["newbalanceOrig"].to_numpy(dtype=float)
        old_dst = (
            raw["oldbalanceDest"].to_numpy(dtype=float)
            if "oldbalanceDest" in raw.columns
            else np.zeros(n)
        )
        new_dst = (
            raw["newbalanceDest"].to_numpy(dtype=float)
            if "newbalanceDest" in raw.columns
            else np.zeros(n)
        )

        # Derive standardized domain features from PaySim-style columns
        step_diff = np.diff(step, prepend=step[0])
        time_since_last = np.clip(step_diff * 3600.0 + 60.0, 10.0, 172800.0)
        balance_drain_ratio = np.clip(amount / (old_org + 1.0), 0.0, 20.0)
        dest_delta = np.abs((new_dst - old_dst) - amount)
        tx_type = (
            raw["type"].astype(str).str.upper()
            if "type" in raw.columns
            else pd.Series(["TRANSFER"] * n)
        )
        high_risk_type = tx_type.isin(["TRANSFER", "CASH_OUT"]).astype(float).to_numpy()

        # Rolling velocity proxies grouped by step
        step_counts = pd.Series(step).map(pd.Series(step).value_counts()).to_numpy(dtype=float)
        freq_1h = np.clip(step_counts / max(1.0, np.median(step_counts)), 1.0, 25.0)
        freq_24h = np.clip(freq_1h * 6.0, 1.0, 80.0)

        out = pd.DataFrame(
            {
                "tx_id": [f"EXT-{i+1:06d}" for i in range(n)],
                "batch_id": np.floor(np.linspace(0, n_batches - 1e-9, n)).astype(int),
                "transaction_amount": amount,
                "time_since_last_tx": time_since_last,
                "tx_frequency_1h": freq_1h,
                "tx_frequency_24h": freq_24h,
                "distance_from_home": np.clip(np.log1p(dest_delta) * 25.0, 0.0, 5000.0),
                "merchant_risk_score": np.clip(0.2 + 0.55 * high_risk_type, 0.0, 1.0),
                "device_trust_score": np.clip(
                    1.0 - 0.5 * (new_org == 0).astype(float) * high_risk_type, 0.05, 0.99
                ),
                "is_foreign_tx": high_risk_type,
                "is_high_risk_country": ((high_risk_type > 0.5) & (balance_drain_ratio > 0.85)).astype(
                    float
                ),
                "account_age_days": np.clip(step * 2.0 + 30.0, 1.0, 3650.0),
                "amount_to_avg_ratio": np.clip(
                    amount / (np.median(amount) + 1e-3), 0.05, 15.0
                ),
            }
        )
        target_col = "isFraud" if "isFraud" in raw.columns else "is_fraud"
        if target_col in raw.columns:
            out["is_fraud"] = raw[target_col].astype(int).to_numpy()
            out["true_is_fraud"] = out["is_fraud"]
        return out

    raise ValueError(
        "Unsupported CSV schema. Provide either native domain columns, "
        "PaySim-style columns, or an explicit column_mapping."
    )
