"""Local Explainable AI (XAI) risk-driver attribution for the Adaptive Ensemble.

Computes per-transaction feature contributions using *symmetric occlusion*
attribution (a two-sided Shapley approximation):

    phi_f = 0.5 * [ (f(x) - f(x with x_f := b_f))  +  (f(b with b_f := x_f) - f(b)) ]

where `x` is the scored transaction, `b` is the typical-profile reference
(training-window medians / modes learned by the active preprocessor), and
`f` is the *weighted* Adaptive Ensemble probability. Because the ensemble is a
weighted sum of base learners, each contribution decomposes exactly into
per-model terms `w_m * phi_f^(m)`, so attributions directly reflect the
currently active dynamic weights.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.data_simulator import BINARY_FEATURES, CONTINUOUS_FEATURES, DOMAIN_FEATURES

# feature -> (label when above typical / flag=1, label when below typical / flag=0, value format)
FEATURE_META: Dict[str, Tuple[str, str, Optional[str]]] = {
    "transaction_amount": ("High Transaction Amount", "Low Transaction Amount", "${:,.2f}"),
    "time_since_last_tx": ("Long Gap Since Last Tx", "Rapid Repeat Transaction", "{:,.0f}s"),
    "tx_frequency_1h": ("High 1h Tx Frequency", "Low 1h Tx Frequency", "{:,.0f} tx"),
    "tx_frequency_24h": ("High 24h Tx Frequency", "Low 24h Tx Frequency", "{:,.0f} tx"),
    "distance_from_home": ("Far From Home Location", "Near Home Location", "{:,.1f} km"),
    "merchant_risk_score": ("High Merchant Risk Score", "Low Merchant Risk Score", "{:.2f}"),
    "device_trust_score": ("High Device Trust Score", "Low Device Trust Score", "{:.2f}"),
    "is_foreign_tx": ("Foreign Transaction Flag", "Domestic Transaction", None),
    "is_high_risk_country": ("High-Risk Country Flag", "Standard-Risk Country", None),
    "account_age_days": ("Established Account Age", "New / Young Account", "{:,.0f} days"),
    "amount_to_avg_ratio": ("High Amount-to-Avg Ratio", "Low Amount-to-Avg Ratio", "{:.2f}x"),
}

MODEL_DISPLAY: Dict[str, str] = {
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "catboost": "CatBoost",
}

ATTRIBUTION_METHOD = (
    "Symmetric occlusion attribution (two-sided Shapley approximation) against the "
    "typical-profile baseline, aggregated through the active dynamic ensemble weights."
)


def reference_profile(ensemble) -> Dict[str, float]:
    """Typical-transaction baseline learned by the ensemble's active preprocessor."""
    prep = ensemble.preprocessor
    cont_stats = np.asarray(prep.cont_imputer.statistics_, dtype=float)
    bin_stats = np.asarray(prep.bin_imputer.statistics_, dtype=float)
    profile = {f: float(v) for f, v in zip(CONTINUOUS_FEATURES, cont_stats)}
    profile.update({f: float(np.clip(np.round(v), 0.0, 1.0)) for f, v in zip(BINARY_FEATURES, bin_stats)})
    return profile


def _format_value(feature: str, value: float) -> str:
    fmt = FEATURE_META[feature][2]
    if fmt is None:
        return "Yes" if value >= 0.5 else "No"
    return fmt.format(value)


def _driver_label(feature: str, value: float, baseline: float) -> str:
    high_label, low_label, fmt = FEATURE_META[feature]
    if fmt is None:
        return high_label if value >= 0.5 else low_label
    tol = max(1e-9, abs(baseline) * 0.02)
    if value > baseline + tol:
        return high_label
    if value < baseline - tol:
        return low_label
    return f"Typical {feature.replace('_', ' ').title()}"


def explain_prediction(ensemble, features: Dict[str, float], top_k: int = 4) -> Dict:
    """Return the top-k contributing risk drivers for a single transaction."""
    base = reference_profile(ensemble)
    x = {f: float(features[f]) for f in DOMAIN_FEATURES}
    n_feat = len(DOMAIN_FEATURES)

    rows: List[Dict[str, float]] = [x, dict(base)]
    for f in DOMAIN_FEATURES:  # remove feature f from x (replace with baseline)
        r = dict(x)
        r[f] = base[f]
        rows.append(r)
    for f in DOMAIN_FEATURES:  # add feature f to baseline
        r = dict(base)
        r[f] = x[f]
        rows.append(r)

    df = pd.DataFrame(rows, columns=DOMAIN_FEATURES)
    ens_prob, member_probs = ensemble.predict_proba_all(df)
    weights = {m: float(w) for m, w in ensemble.weights.items()}

    contributions: Dict[str, float] = {}
    per_model: Dict[str, Dict[str, float]] = {}
    for i, f in enumerate(DOMAIN_FEATURES):
        rm, ad = 2 + i, 2 + n_feat + i
        contributions[f] = 0.5 * ((ens_prob[0] - ens_prob[rm]) + (ens_prob[ad] - ens_prob[1]))
        per_model[f] = {
            m: weights[m] * 0.5 * ((member_probs[m][0] - member_probs[m][rm]) + (member_probs[m][ad] - member_probs[m][1]))
            for m in weights
        }

    ranked = sorted(DOMAIN_FEATURES, key=lambda f: abs(contributions[f]), reverse=True)[:top_k]
    max_abs = max((abs(contributions[f]) for f in ranked), default=0.0)

    drivers: List[Dict] = []
    for f in ranked:
        c = float(contributions[f])
        direction = "risk" if c >= 0.0 else "protective"
        sign = 1.0 if c >= 0.0 else -1.0
        dom_model = max(per_model[f], key=lambda m: sign * per_model[f][m])
        drivers.append(
            {
                "feature": f,
                "label": _driver_label(f, x[f], base[f]),
                "direction": direction,
                "impact_pp": round(c * 100.0, 2),
                "relative_strength": round(abs(c) / max_abs, 4) if max_abs > 1e-12 else 0.0,
                "value": round(x[f], 4),
                "baseline": round(base[f], 4),
                "value_display": _format_value(f, x[f]),
                "baseline_display": _format_value(f, base[f]),
                "dominant_model": MODEL_DISPLAY.get(dom_model, dom_model),
                "dominant_model_weight": round(weights[dom_model], 4),
            }
        )

    return {
        "method": ATTRIBUTION_METHOD,
        "prediction_score": round(float(ens_prob[0]), 5),
        "baseline_score": round(float(ens_prob[1]), 5),
        "drivers": drivers,
        "all_contributions_pp": {f: round(float(contributions[f]) * 100.0, 3) for f in DOMAIN_FEATURES},
    }
