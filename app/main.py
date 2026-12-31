"""FastAPI Backend Server for Adaptive Ensemble Financial Fraud Detection.

Serves the interactive analytical dashboard, real-time single-transaction risk
scoring API, E1–E7 research benchmark metrics, and a live batch-by-batch
concept-drift stream simulator.
"""

from __future__ import annotations

import copy
import json
import threading
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from src.adaptive_ensemble import (
    ENSEMBLE_BASE_MODELS,
    AdaptiveFraudEnsemble,
    StaticEqualWeightEnsemble,
)
from src.data_simulator import DOMAIN_FEATURES, get_preset_samples
from src.evaluator import compute_imbalance_metrics
from src.explainability import explain_prediction

ROOT_DIR = Path(__file__).resolve().parent.parent
APP_DIR = ROOT_DIR / "app"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
DATA_PROC_DIR = ROOT_DIR / "data" / "processed"

DISCLAIMER_TEXT = (
    "Disclaimer: This output is a model-generated risk score for decision "
    "support only and does not constitute proof of fraud."
)

app = FastAPI(
    title="Adaptive Ensemble Financial Fraud Detection API",
    description="Real-time risk scoring, concept drift monitoring, and E1–E7 benchmark dashboard.",
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=str(APP_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(APP_DIR / "templates"))


class TransactionRequest(BaseModel):
    transaction_amount: float = Field(..., ge=0.0, le=100000.0)
    time_since_last_tx: float = Field(..., ge=0.0, le=1000000.0)
    tx_frequency_1h: float = Field(..., ge=0.0, le=500.0)
    tx_frequency_24h: float = Field(..., ge=0.0, le=2000.0)
    distance_from_home: float = Field(..., ge=0.0, le=25000.0)
    merchant_risk_score: float = Field(..., ge=0.0, le=1.0)
    device_trust_score: float = Field(..., ge=0.0, le=1.0)
    is_foreign_tx: float = Field(..., ge=0.0, le=1.0)
    is_high_risk_country: float = Field(..., ge=0.0, le=1.0)
    account_age_days: float = Field(..., ge=0.0, le=20000.0)
    amount_to_avg_ratio: float = Field(..., ge=0.0, le=100.0)


class RuntimeState:
    """Thread-safe holder for trained checkpoints and live batch stream replay."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.loaded: bool = False
        self.adaptive_e5: Optional[AdaptiveFraudEnsemble] = None
        self.adaptive_initial_template: Optional[AdaptiveFraudEnsemble] = None
        self.static_e5: Optional[StaticEqualWeightEnsemble] = None
        self.stream_df: Optional[pd.DataFrame] = None
        self.metadata: Dict = {}

        # Live batch simulator state
        self.live_mode_active: bool = False
        self.live_ensemble: Optional[AdaptiveFraudEnsemble] = None
        self.next_batch_id: int = 3
        self.max_batch_id: int = 19
        self.total_tx_processed: int = 0
        self.total_frauds_detected: int = 0
        self.live_timeline: List[Dict] = []
        self.live_weights_history: List[Dict] = []
        self.live_drift_events: List[Dict] = []

    def ensure_loaded(self) -> None:
        with self.lock:
            if self.loaded:
                return
            adapt_path = MODELS_DIR / "adaptive_ensemble_e5.joblib"
            init_path = MODELS_DIR / "adaptive_ensemble_initial.joblib"
            static_path = MODELS_DIR / "static_ensemble_e5.joblib"
            stream_path = DATA_PROC_DIR / "e5_stream_batches.csv"
            meta_path = MODELS_DIR / "model_metadata.json"

            missing = [
                str(p)
                for p in (adapt_path, init_path, static_path, stream_path, meta_path)
                if not p.exists()
            ]
            if missing:
                raise RuntimeError(
                    f"Required trained artifacts missing: {missing}. "
                    "Run `python -m src.train_pipeline` first."
                )

            self.adaptive_e5 = joblib.load(adapt_path)
            self.adaptive_initial_template = joblib.load(init_path)
            self.static_e5 = joblib.load(static_path)
            self.stream_df = pd.read_csv(stream_path)
            with open(meta_path, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)

            self.max_batch_id = int(self.stream_df["batch_id"].max())
            self._reset_live_unlocked()
            self.loaded = True

    def _reset_live_unlocked(self) -> None:
        self.live_mode_active = False
        self.live_ensemble = copy.deepcopy(self.adaptive_initial_template)
        self.next_batch_id = 3
        init_rows = self.stream_df[self.stream_df["batch_id"] < 3]
        self.total_tx_processed = int(len(init_rows))
        self.total_frauds_detected = int(init_rows["is_fraud"].sum())
        self.live_timeline = []
        self.live_weights_history = []
        self.live_drift_events = []

    def reset_live(self) -> Dict:
        self.ensure_loaded()
        with self.lock:
            self._reset_live_unlocked()
            return self._snapshot_live_unlocked()

    def _batch_regime_label(self, batch_id: int) -> str:
        if batch_id < 7:
            return "Regime A: Classic High-Value Foreign Fraud"
        if batch_id < 13:
            return "Regime B: Sudden Drift (Micro-Tx Smurfing)"
        return "Regime C: Gradual Drift (Spoofed Device ATO)"

    def step_live(self) -> Dict:
        self.ensure_loaded()
        with self.lock:
            if self.next_batch_id > self.max_batch_id:
                return {
                    "completed": True,
                    "message": "All stream batches (3–19) have been processed. Click Reset Stream to replay.",
                    "state": self._snapshot_live_unlocked(),
                }

            b = self.next_batch_id
            bdf = self.stream_df[self.stream_df["batch_id"] == b].reset_index(drop=True)
            y_obs = bdf["is_fraud"].to_numpy(dtype=int)
            y_true = bdf["true_is_fraud"].to_numpy(dtype=int)

            # Static baseline evaluation on the incoming batch
            st_prob, _ = self.static_e5.predict_proba_all(bdf)
            st_metrics = compute_imbalance_metrics(
                y_true, st_prob, threshold=self.static_e5.threshold
            )

            # Live causal Adaptive Ensemble evaluation + drift detection + selective retrain
            adapt_res = self.live_ensemble.process_batch(
                b, bdf, y_observed=y_obs, y_true=y_true
            )
            am = adapt_res["metrics"]
            ev = adapt_res["drift_event"]
            ev["timestamp"] = str(bdf["timestamp"].iloc[0])
            ev["retrained_models"] = adapt_res["retrained_models"]
            ev["regime"] = self._batch_regime_label(b)

            flagged_count = int(
                np.sum(adapt_res["y_prob"] >= self.live_ensemble.threshold)
            )
            self.total_tx_processed += int(len(bdf))
            self.total_frauds_detected += flagged_count
            self.live_mode_active = True

            step_point = {
                "batch_id": int(b),
                "regime": self._batch_regime_label(b),
                "batch_size": int(len(bdf)),
                "flagged_frauds": flagged_count,
                "true_frauds": int(np.sum(y_true == 1)),
                "adaptive_pr_auc": am["pr_auc"],
                "adaptive_f1": am["f1"],
                "adaptive_precision": am["precision"],
                "adaptive_recall": am["recall"],
                "static_pr_auc": st_metrics["pr_auc"],
                "static_f1": st_metrics["f1"],
                "drift_detected": bool(ev["drift_detected"]),
                "warning_detected": bool(ev["warning_detected"]),
                "drift_type": ev["drift_type"],
                "retrained_models": adapt_res["retrained_models"],
            }
            self.live_timeline.append(step_point)
            self.live_weights_history.append(
                {
                    "batch_id": int(b),
                    **adapt_res["weights_after"],
                    "drift_detected": bool(ev["drift_detected"]),
                }
            )
            self.live_drift_events.append(ev)
            self.next_batch_id += 1

            return {
                "completed": False,
                "latest_batch": step_point,
                "latest_drift_event": ev,
                "state": self._snapshot_live_unlocked(),
            }

    def _snapshot_live_unlocked(self) -> Dict:
        ens = self.live_ensemble if self.live_mode_active else self.adaptive_e5
        active_weights = {
            m: round(float(ens.weights[m]), 4) for m in ENSEMBLE_BASE_MODELS
        }
        latest_drift_status = "STABLE"
        if self.live_drift_events:
            last_ev = self.live_drift_events[-1]
            if last_ev["drift_detected"]:
                latest_drift_status = "DRIFT DETECTED"
            elif last_ev["warning_detected"]:
                latest_drift_status = "WARNING"

        mean_pr = (
            round(float(np.mean([p["adaptive_pr_auc"] for p in self.live_timeline])), 4)
            if self.live_timeline
            else None
        )
        mean_f1 = (
            round(float(np.mean([p["adaptive_f1"] for p in self.live_timeline])), 4)
            if self.live_timeline
            else None
        )

        return {
            "live_mode_active": self.live_mode_active,
            "current_batch_id": self.next_batch_id - 1,
            "next_batch_id": self.next_batch_id,
            "max_batch_id": self.max_batch_id,
            "completed": self.next_batch_id > self.max_batch_id,
            "total_tx_processed": self.total_tx_processed,
            "total_frauds_detected": self.total_frauds_detected,
            "drift_status": latest_drift_status,
            "confirmed_drifts_count": sum(
                1 for e in self.live_drift_events if e["drift_detected"]
            ),
            "retrain_events_count": len(self.live_ensemble.retrain_history),
            "current_weights": active_weights,
            "decision_threshold": round(float(ens.threshold), 4),
            "live_mean_pr_auc": mean_pr,
            "live_mean_f1": mean_f1,
            "timeline": self.live_timeline,
            "weights_history": self.live_weights_history,
            "drift_events": self.live_drift_events,
        }

    def predict_transaction(self, features: Dict[str, float]) -> Dict:
        self.ensure_loaded()
        with self.lock:
            active_ens = self.live_ensemble if self.live_mode_active else self.adaptive_e5
            adapt_pred = active_ens.predict_single(features)
            risk_drivers = explain_prediction(active_ens, features, top_k=4)

            df_one = pd.DataFrame([features])
            st_prob_arr, st_members = self.static_e5.predict_proba_all(df_one)
            st_score = float(st_prob_arr[0])
            if st_score >= max(0.70, self.static_e5.threshold + 0.18):
                st_tier = "CRITICAL"
            elif st_score >= self.static_e5.threshold:
                st_tier = "HIGH"
            elif st_score >= max(0.20, self.static_e5.threshold * 0.55):
                st_tier = "MEDIUM"
            else:
                st_tier = "LOW"

            return {
                **adapt_pred,
                "active_model_source": (
                    f"Live Stream Adaptive Ensemble (Batch {self.next_batch_id - 1})"
                    if self.live_mode_active
                    else "Trained E5 Adaptive Ensemble"
                ),
                "static_comparison": {
                    "static_risk_score": round(st_score, 5),
                    "static_risk_tier": st_tier,
                    "static_threshold": round(float(self.static_e5.threshold), 4),
                    "static_flagged": bool(st_score >= self.static_e5.threshold),
                    "static_member_probabilities": {
                        m: round(float(st_members[m][0]), 5)
                        for m in ENSEMBLE_BASE_MODELS
                    },
                },
                "risk_drivers": risk_drivers,
                "disclaimer": DISCLAIMER_TEXT,
            }


STATE = RuntimeState()


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"disclaimer": DISCLAIMER_TEXT},
    )


@app.get("/api/health")
async def health():
    STATE.ensure_loaded()
    return {
        "status": "ok",
        "models_loaded": STATE.loaded,
        "dataset_scale": STATE.metadata.get("dataset_scale", "default"),
        "n_batches": STATE.metadata.get("n_batches", 20),
    }


@app.get("/api/presets")
async def presets():
    return {"presets": get_preset_samples(), "features": DOMAIN_FEATURES}


@app.get("/api/dashboard-data")
async def dashboard_data():
    STATE.ensure_loaded()
    metrics_df = pd.read_csv(REPORTS_DIR / "metrics_by_batch.csv")
    weights_df = pd.read_csv(REPORTS_DIR / "weights_history.csv")
    summary_df = pd.read_csv(REPORTS_DIR / "experiment_summary.csv")

    with open(REPORTS_DIR / "drift_events.json", "r", encoding="utf-8") as f:
        drift_payload = json.load(f)
    with open(REPORTS_DIR / "confusion_matrix.json", "r", encoding="utf-8") as f:
        cm_payload = json.load(f)

    # Reshape E5 batch timeline for Chart.js
    batches = sorted(int(b) for b in metrics_df["batch_id"].unique())
    adapt_rows = metrics_df[metrics_df["model"] == "adaptive_ensemble"].set_index("batch_id")
    static_rows = metrics_df[metrics_df["model"] == "static_equal_ensemble"].set_index("batch_id")
    xgb_rows = metrics_df[metrics_df["model"] == "xgboost"].set_index("batch_id")
    lr_rows = metrics_df[metrics_df["model"] == "logistic_regression"].set_index("batch_id")

    timeline = []
    for b in batches:
        timeline.append(
            {
                "batch_id": b,
                "adaptive_pr_auc": float(adapt_rows.loc[b, "pr_auc"]),
                "adaptive_f1": float(adapt_rows.loc[b, "f1"]),
                "static_pr_auc": float(static_rows.loc[b, "pr_auc"]),
                "static_f1": float(static_rows.loc[b, "f1"]),
                "xgb_pr_auc": float(xgb_rows.loc[b, "pr_auc"]),
                "lr_pr_auc": float(lr_rows.loc[b, "pr_auc"]),
            }
        )

    weights_records = []
    for _, row in weights_df.sort_values("batch_id").iterrows():
        weights_records.append(
            {
                "batch_id": int(row["batch_id"]),
                "random_forest": float(row["post_batch_random_forest"]),
                "xgboost": float(row["post_batch_xgboost"]),
                "lightgbm": float(row["post_batch_lightgbm"]),
                "catboost": float(row["post_batch_catboost"]),
                "drift_detected": bool(row["drift_detected"]),
            }
        )

    e5_adapt_cm = cm_payload["models"]["adaptive_ensemble"]
    total_detected_e5 = int(e5_adapt_cm["tp"] + e5_adapt_cm["fp"])

    return {
        "disclaimer": DISCLAIMER_TEXT,
        "metadata": STATE.metadata,
        "kpis": {
            "total_transactions": int(STATE.metadata["n_samples_per_stream"]),
            "detected_frauds": total_detected_e5,
            "true_positives": int(e5_adapt_cm["tp"]),
            "false_positives": int(e5_adapt_cm["fp"]),
            "drift_events_triggered": sum(
                1 for e in drift_payload["events"] if e["drift_detected"]
            ),
            "adaptive_pr_auc": float(
                STATE.metadata["e5_headline_metrics"]["adaptive_ensemble"]["mean_pr_auc"]
            ),
            "adaptive_f1": float(
                STATE.metadata["e5_headline_metrics"]["adaptive_ensemble"]["mean_f1"]
            ),
            "static_pr_auc": float(
                STATE.metadata["e5_headline_metrics"]["static_equal_ensemble"]["mean_pr_auc"]
            ),
            "static_f1": float(
                STATE.metadata["e5_headline_metrics"]["static_equal_ensemble"]["mean_f1"]
            ),
        },
        "timeline": timeline,
        "weights_history": weights_records,
        "drift_events": drift_payload["events"],
        "experiment_summary": summary_df.to_dict(orient="records"),
        "confusion_matrices": cm_payload["models"],
        "live_state": STATE._snapshot_live_unlocked(),
    }


@app.post("/api/predict")
async def predict(tx: TransactionRequest):
    try:
        return STATE.predict_transaction(tx.model_dump())
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/stream/reset")
async def stream_reset():
    return {"status": "reset", "state": STATE.reset_live()}


@app.post("/api/stream/step")
async def stream_step():
    return STATE.step_live()


@app.get("/api/stream/state")
async def stream_state():
    STATE.ensure_loaded()
    with STATE.lock:
        return STATE._snapshot_live_unlocked()
