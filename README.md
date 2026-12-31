# Adaptive Ensemble Learning for Financial Fraud Detection Under Data Noise and Concept Drift

A reproducible, research-grade Machine Learning system and interactive FastAPI web prototype that detects financial fraud in sequential transaction streams while dynamically adapting to **Data Noise** (missing features, Gaussian/outlier corruption, label noise) and **Concept Drift** (both sudden and gradual fraud-regime shifts).

> **Ethical Decision-Support Disclaimer:** This system produces model-generated risk scores for decision support only and does not constitute proof of fraud.

---

## Key Capabilities

1. **Controlled Synthetic Financial Transaction Stream Benchmark (`src/data_simulator.py`)**
   - Reproducible sequential transaction streams (`random_state=42`) with realistic class imbalance (~2.56% fraud rate) across 20 sequential time batches.
   - Default scale: **25,000 transactions**; supports `--scale full` for **50,000 transactions**.
   - Injects controlled missingness (10%, 20%, 30%), Gaussian feature corruption, heavy-tailed outliers, label noise (2.5%–3.0%), **Sudden Concept Drift** (abrupt shift from classic high-value foreign fraud to rapid domestic micro-transaction smurfing at Batch 7), and **Gradual Concept Drift** (progressive shift toward spoofed-device account takeover across Batches 13–19).
2. **Noise-Robust Preprocessing & Generic CSV Adapter (`src/preprocessing.py`)**
   - Missingness count preservation, median/mode imputation, learned quantile winsorization, domain velocity/ratio engineering, and `RobustScaler`.
   - Includes `load_generic_transaction_csv(...)` supporting native schemas, PaySim-style tabular transaction logs, and custom column mappings.
3. **Pure NumPy/SciPy Concept Drift Detection (`src/drift_detector.py`)**
   - Zero external streaming library dependencies.
   - Combines a one-sided **Page-Hinkley Test** on streaming error degradation (`1 - PR-AUC`), a **Sliding-Window PR-AUC Drop Monitor**, and multivariate **Kolmogorov-Smirnov (KS) + Population Stability Index (PSI)** distribution shift monitors.
4. **Adaptive Ensemble Engine (`src/adaptive_ensemble.py`)**
   - Combines **Random Forest, XGBoost, LightGBM, and CatBoost** using:
     - **Dynamic Performance-Based Weighting:** Temperature-scaled softmax weights with momentum smoothing and diversity floor updated after each batch based on recent PR-AUC & minority-class F1.
     - **Drift-Triggered Selective Retraining:** Selectively retrains lagging base learners on an exponentially recency-weighted sliding window blended with a compact episodic replay anchor (mitigating catastrophic forgetting of classic fraud while adapting immediately to drifted patterns).
5. **Interactive Web Dashboard (`app/`)**
   - Built with **FastAPI + Uvicorn**, **HTML5/CSS3/Vanilla JS**, and **Chart.js** with strict separation of templates, stylesheets, and scripts (zero inline CSS or JS).
   - Features KPI cards, an interactive single-transaction fraud tester with 1-click presets (**Normal**, **Classic Fraud**, **Drifted Micro-Fraud**), a **Live Batch Stream Simulator**, and interactive E1–E7 benchmark charts.

---

## Project Structure

```text
adaptive-ensemble-fraud-detection/
├── data/
│   ├── raw/                     # Generated controlled transaction streams (E1, E4, E5)
│   └── processed/               # Experiment-ready sequential batches for live replay
├── src/
│   ├── data_simulator.py        # Controlled synthetic stream generator (noise + drift)
│   ├── preprocessing.py         # Imputation, outlier clipping, feature engineering, generic CSV adapter
│   ├── drift_detector.py        # Pure numpy/scipy drift detection (Page-Hinkley + PR-AUC drop + KS/PSI)
│   ├── adaptive_ensemble.py     # Adaptive Ensemble (RF, XGBoost, LightGBM, CatBoost) & static baselines
│   ├── evaluator.py             # Imbalance-aware metrics & 300 DPI publication figure generator
│   └── train_pipeline.py        # End-to-end E1–E7 experimental benchmark & artifact exporter
├── models/                      # Serialized .joblib checkpoints & model_metadata.json
├── reports/
│   ├── figures/                 # 300 DPI PNG plots (pr_auc_timeline, weights_evolution, e1_e7_comparison)
│   ├── metrics_by_batch.csv     # Batch-by-batch PR-AUC, F1, Precision, Recall, ROC-AUC (E5)
│   ├── weights_history.csv      # Dynamic model weight trajectories across batches (E5)
│   ├── experiment_summary.csv   # Full E1–E7 model comparison & ablation summary
│   ├── drift_events.json        # Batch drift statistics & selective retrain log
│   └── confusion_matrix.json    # Aggregated TP/FP/TN/FN across models
├── app/
│   ├── main.py                  # FastAPI server (REST APIs + live stream simulator)
│   ├── templates/index.html     # Analytical dashboard HTML template
│   └── static/
│       ├── css/style.css        # Dashboard styling
│       └── js/app.js            # API integration, presets, live stream & Chart.js visuals
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Environment Setup (`venv`)

```powershell
# 1. Create and activate an isolated Python virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# 2. Install dependencies inside venv
pip install -r requirements.txt
```

*(On Linux/macOS, activate via `source venv/bin/activate`.)*

---

## Running Experiments (E1–E7)

```powershell
# Default benchmark (25,000 sequential transactions per stream)
python -m src.train_pipeline --scale default --seed 42

# Full-scale benchmark (50,000 sequential transactions per stream)
python -m src.train_pipeline --scale full --seed 42
```

### Verified E1–E7 Experimental Results (`scale=default`, `seed=42`, Evaluation Batches 3–19)

| Experiment | Logistic Regression (PR-AUC) | Static XGBoost (PR-AUC) | Static Equal Ensemble (PR-AUC) | Proposed Adaptive Ensemble (PR-AUC) | Adaptive F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **E1: Clean Baseline** | 0.9972 | 0.9920 | 0.9940 | **0.9939** | 0.9615 |
| **E2a: 10% Missing Values** | 0.9773 | 0.9880 | 0.9863 | **0.9862** | 0.9411 |
| **E2b: 20% Missing Values** | 0.9606 | 0.9777 | 0.9761 | **0.9765** | 0.9132 |
| **E2c: 30% Missing Values** | 0.9489 | 0.9642 | 0.9643 | **0.9669** | 0.9007 |
| **E3: Feature + Label Noise** | 0.9702 | 0.9872 | 0.9903 | **0.9890** | 0.9264 |
| **E4: Sudden + Gradual Drift** | 0.6425 | 0.5675 | 0.5435 | **0.9516** | 0.8973 |
| **E5: Combined Noise + Drift** | 0.3284 | 0.3483 | 0.4017 | **0.9044** | 0.7996 |

#### Experiment E7 Ablation Study (on E5 Combined Noise + Drift)

| Variant | Mean PR-AUC | Mean F1-Score | Recall | Retrain Events |
| :--- | :---: | :---: | :---: | :---: |
| Static Equal-Weight Ensemble | 0.4017 | 0.3039 | 0.2629 | 0 |
| **E7b: Dynamic Weighting Only** (no retraining) | 0.4105 | 0.3085 | 0.2665 | 0 |
| **E7a: Selective Retraining Only** (fixed weights) | 0.9033 | 0.8130 | 0.8713 | 4 |
| **Full Proposed Adaptive Ensemble** | **0.9044** | **0.7996** | **0.8750** | 4 |

All 300 DPI publication-grade charts are automatically saved to `reports/figures/`:
- `reports/figures/pr_auc_timeline.png`
- `reports/figures/weights_evolution.png`
- `reports/figures/e1_e7_comparison.png`

---

## Running the Interactive Web Prototype

```powershell
# Launch the FastAPI dashboard inside the activated venv
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.



### Interactive Dashboard Preview

#### 1. Executive Summary & E5 Combined Stress-Test KPIs

<img width="1829" height="779" alt="image" src="https://github.com/user-attachments/assets/0bedb235-aa0e-48be-b7fa-0d407d05550d" />



#### 2. Prequential Performance & Dynamic Base-Learner Weight Evolution

<img width="1804" height="731" alt="image" src="https://github.com/user-attachments/assets/f1131a75-84bc-4f07-a14d-e57d7d2d1c8d" />


#### 3. Interactive Transaction Fraud Tester & XAI Risk Drivers

<img width="1297" height="928" alt="image" src="https://github.com/user-attachments/assets/4f299985-e6e0-4c21-888f-b6b49dad2e6e" />


#### 4. E1–E7 Benchmark Performance Across Noise & Drift Regimes

![E1-E7 Benchmark Comparison](reports/figures/e1_e7_comparison.png)



### Available API Endpoints
- `GET /` — Interactive analytical dashboard UI
- `GET /api/health` — Server and model checkpoint status
- `GET /api/presets` — Normal, Classic Fraud, and Drifted Micro-Fraud preset transactions
- `GET /api/dashboard-data` — Complete E1–E7 benchmark summary, E5 timelines, weights, drift events, and confusion matrices
- `POST /api/predict` — Score a single transaction with both the active Adaptive Ensemble and the Static Equal-Weight Ensemble
- `POST /api/stream/reset` & `POST /api/stream/step` — Control the live batch-by-batch concept-drift stream simulator
