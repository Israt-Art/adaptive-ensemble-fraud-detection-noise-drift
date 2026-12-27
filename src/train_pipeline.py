"""End-to-End Experimental Benchmark Pipeline (Experiments E1–E7).

Runs controlled financial fraud stream benchmarks across:
  - E1: Clean Baseline
  - E2: Missing Value Robustness (10%, 20%, 30%)
  - E3: Feature & Label Noise
  - E4: Sudden & Gradual Concept Drift
  - E5: Combined Corruption + Concept Drift (Primary Stress Test)
  - E6: Comprehensive Model Comparison (LR, RF, XGBoost, LightGBM, CatBoost,
        Static Equal-Weight Ensemble, Proposed Adaptive Ensemble)
  - E7: Ablation Study (Retraining-Only vs Weighting-Only vs Full Adaptive)

Exports serialized checkpoints (`models/`), CSV/JSON reports (`reports/`),
and 300 DPI publication-grade figures (`reports/figures/`).
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd

from src.adaptive_ensemble import (
    ALL_COMPARED_MODELS,
    ENSEMBLE_BASE_MODELS,
    AdaptiveFraudEnsemble,
    StaticEqualWeightEnsemble,
    build_base_model,
)
from src.data_simulator import (
    DOMAIN_FEATURES,
    build_scenario_config,
    generate_transaction_stream,
)
from src.evaluator import (
    compute_imbalance_metrics,
    find_optimal_f1_threshold,
    plot_e1_e7_comparison,
    plot_pr_auc_timeline,
    plot_weights_evolution,
)
from src.preprocessing import ALL_MODEL_FEATURES, TransactionPreprocessor

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROC_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"


def _evaluate_scenario(
    experiment_name: str,
    df: pd.DataFrame,
    seed: int = 42,
    save_initial_adaptive: bool = False,
) -> Dict:
    """Run all 7 models (E6 suite) on one sequential stream scenario."""
    df_train = df[df["batch_id"].isin([0, 1])].reset_index(drop=True)
    df_val = df[df["batch_id"] == 2].reset_index(drop=True)
    y_train_obs = df_train["is_fraud"].to_numpy(dtype=int)
    y_val_obs = df_val["is_fraud"].to_numpy(dtype=int)

    # 1. Logistic Regression baseline (static)
    lr_prep = TransactionPreprocessor()
    X_train_lr = lr_prep.fit_transform(df_train)
    X_val_lr = lr_prep.transform(df_val)
    lr_model = build_base_model("logistic_regression", y_train_obs, random_state=seed)
    lr_model.fit(X_train_lr, y_train_obs)
    lr_val_prob = lr_model.predict_proba(X_val_lr)[:, 1]
    lr_thresh = find_optimal_f1_threshold(y_val_obs, lr_val_prob)

    # 2. Static individual tree models + Static Equal-Weight Ensemble
    static_ens = StaticEqualWeightEnsemble(random_state=seed).fit(
        df_train, y_train_obs, df_val, y_val_obs
    )

    # 3. Proposed Adaptive Ensemble
    adaptive_ens = AdaptiveFraudEnsemble(
        random_state=seed,
        enable_dynamic_weighting=True,
        enable_selective_retraining=True,
    ).fit_initial(df_train, y_train_obs, df_val, y_val_obs)

    if save_initial_adaptive:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(adaptive_ens, MODELS_DIR / "adaptive_ensemble_initial.joblib")

    batch_rows: List[Dict] = []
    drift_events: List[Dict] = []
    agg_cm: Dict[str, Dict[str, int]] = {
        m: {"tp": 0, "fp": 0, "tn": 0, "fn": 0} for m in ALL_COMPARED_MODELS
    }

    eval_batches = sorted(int(b) for b in df["batch_id"].unique() if b >= 3)
    for b in eval_batches:
        bdf = df[df["batch_id"] == b].reset_index(drop=True)
        y_obs = bdf["is_fraud"].to_numpy(dtype=int)
        y_true = bdf["true_is_fraud"].to_numpy(dtype=int)
        batch_ts = str(bdf["timestamp"].iloc[0])

        # Logistic Regression
        X_b_lr = lr_prep.transform(bdf)
        lr_prob = lr_model.predict_proba(X_b_lr)[:, 1]
        lr_m = compute_imbalance_metrics(y_true, lr_prob, threshold=lr_thresh)
        _append_batch_row(batch_rows, agg_cm, experiment_name, b, batch_ts, "logistic_regression", lr_m)

        # Static Equal-Weight Ensemble & Static Base Learners
        st_prob, st_member_probs = static_ens.predict_proba_all(bdf)
        for m_name in ENSEMBLE_BASE_MODELS:
            mm = compute_imbalance_metrics(
                y_true, st_member_probs[m_name], threshold=static_ens.model_thresholds[m_name]
            )
            _append_batch_row(batch_rows, agg_cm, experiment_name, b, batch_ts, m_name, mm)

        st_m = compute_imbalance_metrics(y_true, st_prob, threshold=static_ens.threshold)
        _append_batch_row(batch_rows, agg_cm, experiment_name, b, batch_ts, "static_equal_ensemble", st_m)

        # Proposed Adaptive Ensemble (prequential test-then-adapt)
        adapt_res = adaptive_ens.process_batch(b, bdf, y_observed=y_obs, y_true=y_true)
        _append_batch_row(
            batch_rows, agg_cm, experiment_name, b, batch_ts, "adaptive_ensemble", adapt_res["metrics"]
        )

        ev = adapt_res["drift_event"]
        ev["timestamp"] = batch_ts
        ev["retrained_models"] = adapt_res["retrained_models"]
        drift_events.append(ev)

    batch_df = pd.DataFrame(batch_rows)
    summary_rows = _summarize_experiment(
        experiment_name=experiment_name,
        batch_df=batch_df,
        agg_cm=agg_cm,
        drift_triggers=sum(1 for e in drift_events if e["drift_detected"]),
        retrain_events=len(adaptive_ens.retrain_history),
    )

    return {
        "experiment": experiment_name,
        "batch_df": batch_df,
        "summary_rows": summary_rows,
        "weights_df": pd.DataFrame(adaptive_ens.weights_history),
        "drift_events": drift_events,
        "confusion_matrices": agg_cm,
        "static_ensemble": static_ens,
        "adaptive_ensemble": adaptive_ens,
    }


def _evaluate_ablation_e7(df_e5: pd.DataFrame, seed: int = 42) -> Dict:
    """Run Experiment E7 Ablation Study on the E5 Combined Noise + Drift stream.

    Evaluates:
      - E7a (`ablation_retrain_only`): Selective Retraining ONLY (fixed 25% weights).
      - E7b (`ablation_weighting_only`): Dynamic Weighting ONLY (no retraining).
    """
    df_train = df_e5[df_e5["batch_id"].isin([0, 1])].reset_index(drop=True)
    df_val = df_e5[df_e5["batch_id"] == 2].reset_index(drop=True)
    y_train_obs = df_train["is_fraud"].to_numpy(dtype=int)
    y_val_obs = df_val["is_fraud"].to_numpy(dtype=int)

    variants = {
        "ablation_retrain_only": AdaptiveFraudEnsemble(
            random_state=seed,
            enable_dynamic_weighting=False,
            enable_selective_retraining=True,
        ).fit_initial(df_train, y_train_obs, df_val, y_val_obs),
        "ablation_weighting_only": AdaptiveFraudEnsemble(
            random_state=seed,
            enable_dynamic_weighting=True,
            enable_selective_retraining=False,
        ).fit_initial(df_train, y_train_obs, df_val, y_val_obs),
    }

    batch_rows: List[Dict] = []
    agg_cm: Dict[str, Dict[str, int]] = {
        k: {"tp": 0, "fp": 0, "tn": 0, "fn": 0} for k in variants
    }
    drift_counts: Dict[str, int] = {k: 0 for k in variants}

    eval_batches = sorted(int(b) for b in df_e5["batch_id"].unique() if b >= 3)
    for b in eval_batches:
        bdf = df_e5[df_e5["batch_id"] == b].reset_index(drop=True)
        y_obs = bdf["is_fraud"].to_numpy(dtype=int)
        y_true = bdf["true_is_fraud"].to_numpy(dtype=int)
        batch_ts = str(bdf["timestamp"].iloc[0])

        for v_name, ens in variants.items():
            res = ens.process_batch(b, bdf, y_observed=y_obs, y_true=y_true)
            _append_batch_row(
                batch_rows, agg_cm, "E7_ablation_combined", b, batch_ts, v_name, res["metrics"]
            )
            if res["drift_event"]["drift_detected"]:
                drift_counts[v_name] += 1

    batch_df = pd.DataFrame(batch_rows)
    summary_rows: List[Dict] = []
    for v_name, ens in variants.items():
        sub = batch_df[batch_df["model"] == v_name]
        cm = agg_cm[v_name]
        summary_rows.append(
            {
                "experiment": "E7_ablation_combined",
                "model": v_name,
                "mean_pr_auc": round(float(sub["pr_auc"].mean()), 5),
                "std_pr_auc": round(float(sub["pr_auc"].std()), 5),
                "mean_f1": round(float(sub["f1"].mean()), 5),
                "mean_precision": round(float(sub["precision"].mean()), 5),
                "mean_recall": round(float(sub["recall"].mean()), 5),
                "mean_roc_auc": round(float(sub["roc_auc"].mean()), 5),
                "total_tp": int(cm["tp"]),
                "total_fp": int(cm["fp"]),
                "total_tn": int(cm["tn"]),
                "total_fn": int(cm["fn"]),
                "drift_triggers": int(drift_counts[v_name]),
                "retrain_events": int(len(ens.retrain_history)),
            }
        )

    return {
        "batch_df": batch_df,
        "summary_rows": summary_rows,
        "confusion_matrices": agg_cm,
    }


def _append_batch_row(
    rows: List[Dict],
    agg_cm: Dict[str, Dict[str, int]],
    experiment_name: str,
    batch_id: int,
    timestamp: str,
    model_name: str,
    m: Dict[str, float],
) -> None:
    rows.append(
        {
            "experiment": experiment_name,
            "batch_id": int(batch_id),
            "timestamp": timestamp,
            "model": model_name,
            "pr_auc": m["pr_auc"],
            "f1": m["f1"],
            "precision": m["precision"],
            "recall": m["recall"],
            "roc_auc": m["roc_auc"],
            "tp": m["tp"],
            "fp": m["fp"],
            "tn": m["tn"],
            "fn": m["fn"],
        }
    )
    agg_cm[model_name]["tp"] += int(m["tp"])
    agg_cm[model_name]["fp"] += int(m["fp"])
    agg_cm[model_name]["tn"] += int(m["tn"])
    agg_cm[model_name]["fn"] += int(m["fn"])


def _summarize_experiment(
    experiment_name: str,
    batch_df: pd.DataFrame,
    agg_cm: Dict[str, Dict[str, int]],
    drift_triggers: int,
    retrain_events: int,
) -> List[Dict]:
    summary_rows: List[Dict] = []
    for model_name in ALL_COMPARED_MODELS:
        sub = batch_df[batch_df["model"] == model_name]
        cm = agg_cm[model_name]
        summary_rows.append(
            {
                "experiment": experiment_name,
                "model": model_name,
                "mean_pr_auc": round(float(sub["pr_auc"].mean()), 5),
                "std_pr_auc": round(float(sub["pr_auc"].std()), 5),
                "mean_f1": round(float(sub["f1"].mean()), 5),
                "mean_precision": round(float(sub["precision"].mean()), 5),
                "mean_recall": round(float(sub["recall"].mean()), 5),
                "mean_roc_auc": round(float(sub["roc_auc"].mean()), 5),
                "total_tp": int(cm["tp"]),
                "total_fp": int(cm["fp"]),
                "total_tn": int(cm["tn"]),
                "total_fn": int(cm["fn"]),
                "drift_triggers": int(drift_triggers) if model_name == "adaptive_ensemble" else 0,
                "retrain_events": int(retrain_events) if model_name == "adaptive_ensemble" else 0,
            }
        )
    return summary_rows


def run_all_experiments(scale: str = "default", seed: int = 42) -> Dict:
    """Execute the full E1–E7 experimental benchmark and export all artifacts."""
    t0 = time.time()
    for d in (DATA_RAW_DIR, DATA_PROC_DIR, MODELS_DIR, REPORTS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)

    scenarios = [
        "E1_clean",
        "E2_missing_10",
        "E2_missing_20",
        "E2_missing_30",
        "E3_noise",
        "E4_drift",
        "E5_combined",
    ]

    all_summary_rows: List[Dict] = []
    e5_result: Dict = {}
    e5_df: pd.DataFrame = pd.DataFrame()
    e5_meta: Dict = {}

    for idx, sc_name in enumerate(scenarios):
        print(f"\n[{idx + 1}/{len(scenarios) + 1}] Running {sc_name} (scale={scale}) ...")
        cfg = build_scenario_config(sc_name, scale=scale, random_state=seed)
        df_stream, meta = generate_transaction_stream(cfg)

        # Persist primary raw streams for reproducibility
        if sc_name in ("E1_clean", "E4_drift", "E5_combined"):
            df_stream.to_csv(DATA_RAW_DIR / f"{sc_name}.csv", index=False)

        is_e5 = sc_name == "E5_combined"
        res = _evaluate_scenario(
            experiment_name=sc_name,
            df=df_stream,
            seed=seed,
            save_initial_adaptive=is_e5,
        )
        all_summary_rows.extend(res["summary_rows"])

        # Print concise comparison line
        row_map = {r["model"]: r for r in res["summary_rows"]}
        print(
            f"   LR={row_map['logistic_regression']['mean_pr_auc']:.4f} | "
            f"XGB={row_map['xgboost']['mean_pr_auc']:.4f} | "
            f"StaticEns={row_map['static_equal_ensemble']['mean_pr_auc']:.4f} | "
            f"AdaptiveEns={row_map['adaptive_ensemble']['mean_pr_auc']:.4f} "
            f"(F1={row_map['adaptive_ensemble']['mean_f1']:.4f}, "
            f"drifts={row_map['adaptive_ensemble']['drift_triggers']}, "
            f"retrains={row_map['adaptive_ensemble']['retrain_events']})"
        )

        if is_e5:
            e5_result = res
            e5_df = df_stream
            e5_meta = meta

    # Run Experiment E7 Ablation Study on E5 Combined stream
    print(f"\n[{len(scenarios) + 1}/{len(scenarios) + 1}] Running E7_ablation_combined ...")
    e7_res = _evaluate_ablation_e7(e5_df, seed=seed)
    all_summary_rows.extend(e7_res["summary_rows"])
    for r in e7_res["summary_rows"]:
        print(
            f"   {r['model']:26s} | PR-AUC={r['mean_pr_auc']:.4f} | "
            f"F1={r['mean_f1']:.4f} | retrains={r['retrain_events']}"
        )

    # Save processed E5 batch dataset for live web stream replay
    e5_df.to_csv(DATA_PROC_DIR / "e5_stream_batches.csv", index=False)

    # Export CSV / JSON research reports
    summary_df = pd.DataFrame(all_summary_rows)
    summary_df.to_csv(REPORTS_DIR / "experiment_summary.csv", index=False)

    metrics_by_batch_df = e5_result["batch_df"]
    metrics_by_batch_df.to_csv(REPORTS_DIR / "metrics_by_batch.csv", index=False)

    weights_df = e5_result["weights_df"]
    weights_df.to_csv(REPORTS_DIR / "weights_history.csv", index=False)

    with open(REPORTS_DIR / "drift_events.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "scenario": "E5_combined",
                "sudden_drift_batch": 7,
                "gradual_drift_start_batch": 13,
                "gradual_drift_end_batch": 19,
                "events": e5_result["drift_events"],
            },
            f,
            indent=2,
        )

    combined_cm = {
        **e5_result["confusion_matrices"],
        **e7_res["confusion_matrices"],
    }
    with open(REPORTS_DIR / "confusion_matrix.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "scenario": "E5_combined_and_E7_ablation",
                "models": combined_cm,
            },
            f,
            indent=2,
        )

    # Export trained model checkpoints
    adaptive_model: AdaptiveFraudEnsemble = e5_result["adaptive_ensemble"]
    static_model: StaticEqualWeightEnsemble = e5_result["static_ensemble"]
    joblib.dump(adaptive_model, MODELS_DIR / "adaptive_ensemble_e5.joblib")
    joblib.dump(static_model, MODELS_DIR / "static_ensemble_e5.joblib")

    # Generate 300 DPI publication figures
    fig1 = plot_pr_auc_timeline(
        metrics_by_batch_df, e5_result["drift_events"], FIGURES_DIR / "pr_auc_timeline.png"
    )
    fig2 = plot_weights_evolution(
        weights_df, e5_result["drift_events"], FIGURES_DIR / "weights_evolution.png"
    )
    fig3 = plot_e1_e7_comparison(summary_df, FIGURES_DIR / "e1_e7_comparison.png")

    # Save model metadata JSON
    e5_summary_map = {r["model"]: r for r in e5_result["summary_rows"]}
    elapsed = round(time.time() - t0, 2)
    metadata = {
        "project_title": "Adaptive Ensemble Learning for Financial Fraud Detection Under Data Noise and Concept Drift",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_scale": scale,
        "random_state": seed,
        "n_samples_per_stream": e5_meta["n_samples"],
        "n_batches": e5_meta["n_batches"],
        "domain_features": DOMAIN_FEATURES,
        "engineered_features": ALL_MODEL_FEATURES,
        "ensemble_base_models": ENSEMBLE_BASE_MODELS,
        "final_adaptive_weights": {
            m: round(float(adaptive_model.weights[m]), 4) for m in ENSEMBLE_BASE_MODELS
        },
        "adaptive_decision_threshold": round(float(adaptive_model.threshold), 4),
        "static_decision_threshold": round(float(static_model.threshold), 4),
        "e5_headline_metrics": {
            "adaptive_ensemble": e5_summary_map["adaptive_ensemble"],
            "static_equal_ensemble": e5_summary_map["static_equal_ensemble"],
            "logistic_regression": e5_summary_map["logistic_regression"],
        },
        "figures": [str(fig1.name), str(fig2.name), str(fig3.name)],
        "elapsed_seconds": elapsed,
    }
    with open(MODELS_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\n=== Pipeline complete in {elapsed:.1f}s ===")
    print(f"Reports saved to: {REPORTS_DIR}")
    print(f"Figures saved to: {FIGURES_DIR}")
    print(f"Models saved to:  {MODELS_DIR}")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Experiments E1–E7 and export research artifacts."
    )
    parser.add_argument(
        "--scale",
        choices=["default", "full"],
        default="default",
        help="default=25,000 tx/stream; full=50,000 tx/stream.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()
    run_all_experiments(scale=args.scale, seed=args.seed)


if __name__ == "__main__":
    main()
