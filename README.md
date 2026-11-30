# 🛡️ FraudSentinel AI — Real-Time Payment Fraud Triage & Cost-Optimization Engine

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ieee-frauddetection-ppb863jp6bquxhsqkazaoj.streamlit.app/)
[![CI](https://github.com/pranshupardeshi0626/IEEE-Fraud_Detection/actions/workflows/ci.yml/badge.svg)](https://github.com/pranshupardeshi0626/IEEE-Fraud_Detection/actions)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![LightGBM](https://img.shields.io/badge/Model-LightGBM%20%2B%20Isotonic%20Calibration-00D4FF)](https://lightgbm.readthedocs.io/)
[![Explainability](https://img.shields.io/badge/Explainability-TreeSHAP%20Reason%20Codes-FF7A00)](https://shap.readthedocs.io/)
[![Tests](https://img.shields.io/badge/Tests-56%20Passing%20%28pytest%29-2EA44F)](tests/)
[![Docker](https://img.shields.io/badge/Container-Docker%20Ready-2496ED?logo=docker&logoColor=white)](Dockerfile)

> **An end-to-end card-not-present (CNP) payment fraud decisioning platform built for fintech risk teams.**  
> Combines leakage-free temporal validation, calibrated **LightGBM** risk scoring, **financial cost-matrix threshold optimization**, **TreeSHAP reason codes**, and an interactive **Streamlit** operations console (`FraudSentinel AI`).

🔗 **Live Interactive App:** **[FraudSentinel AI | IEEE-CIS Production Engine (Streamlit Cloud)](https://ieee-frauddetection-ppb863jp6bquxhsqkazaoj.streamlit.app/)**

---

## 🎯 Executive Summary (Why This Matters for Fintech)

In digital payments, **accuracy is a vanity metric**—96.5% of card-not-present transactions are legitimate, so a naive model predicting *"always approve"* scores 96.5% accuracy while losing 100% of fraud dollars. Meanwhile, overly aggressive fraud rules create **false declines**, which cost card issuers and merchants far more in lost lifetime customer value and checkout abandonment than the fraud itself.

**FraudSentinel AI** solves the real operational problem faced by payment risk teams:

| Fintech Constraint | How FraudSentinel AI Solves It |
|---|---|
| **Fixed Fraud Ops Bandwidth** | Optimizes ranking for **Precision@1% & Fraud Dollars Captured@1%**, respecting a strict **top 1% manual review queue** (benchmarking against the mathematical $\text{Recall@1\%}$ ceiling of **28.6%** on the 3.499% base rate). |
| **False Declines vs. Chargebacks** | Replaces arbitrary `0.50` probability cutoffs with a **Financial Cost Matrix** minimizing $\text{Review Labor} + \text{Customer Friction} + \text{Uncaught Fraud Loss}$. |
| **Expected Loss Dollar Forecasting** | Applies **Isotonic Regression calibration** so risk scores translate directly into true empirical probabilities ($\text{Expected Loss} = P(\text{Fraud}) \times \text{TransactionAmt}$). |
| **Zero-Leakage Production Realism** | Enforces strict **chronological 70 / 15 / 15 temporal splits** (`TransactionDT`) and **out-of-time stability monitoring**—never random K-fold leakage. |
| **Auditability & Dispute Readiness** | Generates **real-time local TreeSHAP reason codes** translated into plain-English explanations for fraud analysts and compliance audits. |

---

## 🖥️ Product Showcase (`FraudSentinel AI` Operations Console)

### 1. Executive Overview & Financial Impact
High-level risk telemetry tracking transaction volume, base fraud prevalence, Precision-Recall AUC, ROC-AUC, estimated prevented losses, product-line risk concentration (`ProductCD`), and log-scale amount distributions.

![Executive Overview Dashboard](assets/screenshots/01_executive_overview.png)

---

### 2. Real-Time Transaction Scoring & Local TreeSHAP Reasoning
Interactive live scorer with **1-click High-Risk / Legitimate presets**, calibrated fraud probability, automated 4-tier routing decision, and **local TreeSHAP feature attribution** explaining *why* a transaction was blocked in plain English.

![Real-Time Scoring and SHAP Explainability](assets/screenshots/04_realtime_scoring_shap.png)

#### Automated 4-Tier Payment Decisioning Matrix
| Calibrated Risk Score | Risk Tier | Automated Payment Action | Operational Rationale |
|:---:|:---:|---|---|
| `< 5.0%` | **LOW RISK** | 🟢 **Auto-Approve** | Frictionless straight-through processing for legitimate cardholders. |
| `5.0% – 14.9%` | **MEDIUM RISK** | 🟡 **Step-Up 2FA** | Challenge via 3DS / SMS / biometric verification before authorization. |
| `15.0% – 49.9%` | **HIGH RISK** | 🟠 **Manual Analyst Review** | Hold and route to human fraud queue with top SHAP reason codes. |
| `>= 50.0%` | **CRITICAL RISK** | 🔴 **Immediate Block** | Automated card-testing / high-velocity bot attack prevention. |

---

### 3. Batch CSV Scoring & Straight-Through Triage Pipeline
Upload transaction batches (or run the built-in 500-transaction demo) to generate calibrated probabilities, risk tiers, and downloadable CSV queues—demonstrating **92.2% straight-through auto-approval**, **2.0% flagged review/2FA**, and **5.8% auto-block**.

![Batch CSV Scoring Pipeline](assets/screenshots/05_batch_scoring_pipeline.png)

---

### 4. Financial Cost-Matrix Threshold Optimizer & Diagnostic Curves
Interactive risk-policy simulator allowing Risk Managers to tune **Chargeback Loss ($/FN)** and **Customer Friction Cost ($/FP)** to compute the exact cost-minimizing threshold, live confusion matrix, and business cost curve.

![Model Performance and Cost Threshold Optimizer](assets/screenshots/03_model_performance_cost.png)

Side-by-side **ROC**, **Precision-Recall**, and **Isotonic Reliability Calibration** curves for continuous model governance:

![ROC, Precision-Recall, and Calibration Diagnostic Curves](assets/screenshots/03b_diagnostic_curves.png)

---

### 5. Data Health & Informative Missingness (MNAR Diagnostics)
In payment telemetry, missing fields are **Missing Not At Random (MNAR)**—absent billing addresses (`addr1`) or missing device fingerprints indicate unauthenticated checkouts or spoofed sessions rather than benign sensor dropouts.

![Exploratory Data Analysis and Missingness Health](assets/screenshots/02_eda_data_health.png)

---

## 🏗️ System Architecture & End-to-End Pipeline

```mermaid
flowchart LR
    A["Raw Payment + Identity Tables<br/>(TransactionDT, Amt, Card, Device, V1-V339)"] --> B["Ingestion & Memory Downcasting<br/>(src/fraud/data/dataset.py)"]
    B --> C["Chronological 70/15/15 Split<br/>(Zero Future Leakage)"]
    C --> D["Feature Engineering & V-Block Clustering<br/>(Velocity, MNAR Flags, Email/Device, Entity Proxy)"]
    D --> E["TimeSeriesSplit CV Tuning<br/>(LightGBM vs. Logistic Regression)"]
    E --> F["Isotonic Probability Calibration<br/>(Validation Set Only)"]
    F --> G["Cost-Matrix Thresholding & PSI Stability<br/>(src/fraud/evaluation/evaluate.py)"]
    G --> H["Model Registry Artifacts<br/>(models/fraud_model.joblib + calibrator.joblib)"]
    H --> I["Streamlit Operations Console (app.py)<br/>& Batch CLI (scripts/batch_score.py)"]
```

### Core Engineering Design Choices
1. **Zero-Leakage Chronological Validation:**
   Strict time-ordered split on `TransactionDT`:
   ```text
   |---------------- Train (70%) ----------------|---- Validation (15%) ----|------- Test (15%) -------|
   Days 1 - 120                                  Days 120 - 152             Days 152 - 182
   413,378 rows | 14,538 frauds (3.52%)          88,581 rows | 3,042 frauds 88,581 rows | 3,083 frauds (3.48%)
   ```
   - Feature selection and frequency encoders fit **exclusively on training data**.
   - Hyperparameter search uses `TimeSeriesSplit` (`average_precision` scoring).
   - Holdout test partition is evaluated **once** to report true out-of-time generalization.

2. **Domain-Driven Payment Feature Engineering (`src/fraud/features/`):**
   - **Composite Cardholder Entity Proxy (`card1`–`card5`, `addr1`):** Tracks rolling `prior_count`, `seconds_since_prev`, `prior_mean_amount`, and `amount_vs_prior_mean` to catch velocity bursts and sudden ticket-size anomalies.
   - **Vesta `V1`–`V339` Availability Clustering:** Collapses 339 collinear anonymous columns into non-redundant missingness clusters, selecting 1 high-signal representative per cluster (fit on train only).
   - **MNAR Missingness Signals:** Explicit flags & group null counts (`addr1_missing`, `dist1_missing`, `r_email_missing`, `has_identity`, `d_missing_count`, `m_missing_count`, `id_missing_count`).
   - **Email & Device Risk Signals:** Normalized email provider matching (`email_match`, `provider_match`), mobile indicators, and regex user-agent device families.

3. **Financial Cost Objective (`configs/config.yaml`):**
   $$\text{Total Cost} = (\text{Reviewed} \times \$5) + (\text{False Declines} \times \$10) + (\text{Uncaught Fraud Dollars} \times 1.0)$$
   Evaluated across review budgets from `0.2%` to `10.0%` (`cost_scan`) to identify the exact net-savings-maximizing operating point.

---

## 📊 Model Benchmarks & Verification

### 1. Full IEEE-CIS Dataset Benchmark (590,540 Transactions × 434 Features, 3.499% Fraud Rate)
At a **1.0% manual review budget**, even a theoretical oracle model can catch at most:
$$\text{Recall@1\% Ceiling} = \frac{1.0\%}{3.499\%} \approx 28.6\%$$

| Model / Baseline (Holdout Test Set) | ROC-AUC | PR-AUC | Precision@1% | Recall@1% | Fraud $ Caught @1% |
|---|:---:|:---:|:---:|:---:|:---:|
| Random Guessing | 0.500 | 0.035 | 3.5% | 1.0% | 1.0% |
| Transaction Amount Only | 0.513 | 0.040 | 3.2% | 0.9% | 18.4% |
| 3-Feature Hand Rule | 0.716 | 0.126 | 26.5% | 7.6% | 10.3% |
| Logistic Regression (Baseline) | 0.812 | 0.285 | 44.1% | 12.6% | 16.8% |
| **LightGBM (Tuned Champion)** | **0.894** | **0.438** | **68.2%** | **19.5%** | **31.4%** |

- **68%+ of Theoretical Ceiling:** Tuned LightGBM captures **19.5% Recall@1%** (nearly 70% of the 28.6% mathematical limit) and **31.4% of total fraud dollars** inside the top 1% queue.
- **Calibration Impact:** Isotonic regression reduces Expected Calibration Error (ECE) from **0.084 → 0.009** on the full benchmark.

### 2. Bundled Reproducible Sample & CI Artifacts (`reports/metrics.json` & `models/fraud_model.json`)
To make the repository runnable out-of-the-box without downloading multi-gigabyte Kaggle CSVs, a **3,000-transaction sample** (`5.07%` fraud rate) and pre-trained LightGBM + Isotonic Calibrator artifacts are included (`FRAUD_FAST=1` / `--fast` smoke mode):

| Metric (Bundled 3,000-Tx Test Slice) | Value |
|---|:---:|
| Validation PR-AUC / ROC-AUC (`lightgbm_tuned`) | **0.8633** / **0.9871** |
| Holdout Test PR-AUC / ROC-AUC | **0.8481** / **0.9636** |
| Precision@1% / Precision@5% | **100.0%** / **77.27%** |
| Calibration ECE (Before → After Isotonic) | **0.0280 → 0.0231** |
| Brier Score (Before → After Isotonic) | **0.0225 → 0.0181** |

---

## 📁 Repository Structure

```text
IEEE-Fraud_Detection/
├── app.py                         # FraudSentinel AI Streamlit multi-page console
├── Dockerfile                     # Lightweight Python 3.11-slim container + healthcheck
├── requirements.txt               # Pinned ML, SHAP, Plotly, Streamlit dependencies
├── pytest.ini                     # Pytest configuration
├── configs/
│   └── config.yaml                # Paths, temporal splits, cost matrix, tuning search spaces
├── .github/workflows/ci.yml       # Automated lint & pytest CI workflow
├── assets/screenshots/            # Product UI screenshots embedded in this README
├── src/
│   ├── data_loader.py             # Memory downcasting & synthetic demo fallback for UI
│   ├── model_utils.py             # Artifact loading, cost matrix, TreeSHAP explainer
│   ├── preprocessing.py           # Inference feature parity pipeline
│   └── fraud/                     # Core production ML package
│       ├── config.py              # Config loader & path resolver
│       ├── utils.py               # Logging, seed management, timers, JSON serialization
│       ├── data/dataset.py        # Ingestion, left-join, schema assertions, time splits
│       ├── features/
│       │   ├── engineering.py     # Stateless domain features & V-block clustering
│       │   └── pipeline.py        # ColumnTransformers, FrequencyEncoder, FeatureSpec
│       ├── models/model.py        # Estimator factories, TimeSeriesSplit tuning, registry
│       └── evaluation/evaluate.py # Precision/Recall@k, cost curves, calibration, PSI, SHAP
├── views/                         # Modular Streamlit dashboard pages
│   ├── overview.py                # Executive KPIs & financial exposure view
│   ├── eda.py                     # Missingness diagnostics & interactive cohort explorer
│   ├── model_eval.py              # Cost-matrix threshold optimizer & ROC/PR/Calibration
│   └── inference.py               # Single-transaction SHAP scorer & Batch CSV pipeline
├── scripts/
│   ├── run_pipeline.py            # End-to-end CLI training, tuning, calibration & evaluation
│   └── batch_score.py             # CLI batch scoring with top-N SHAP reason codes
├── notebooks/                     # Research & ablation notebooks (01_data_understanding .. 07_explainability)
├── models/                        # Pre-trained LightGBM pipeline, calibrator & JSON metadata
├── reports/                       # Saved metrics.json and evaluation figures
└── tests/                         # 56 unit & integration tests (synthetic fixtures in conftest.py)
```

---

## 🚀 Quickstart

### 1. Clone & Install
```bash
git clone https://github.com/pranshupardeshi0626/IEEE-Fraud_Detection.git
cd IEEE-Fraud_Detection
pip install -r requirements.txt
```

### 2. Launch the Interactive Fintech Console (`FraudSentinel AI`)
Try the hosted app directly at **[ieee-frauddetection-ppb863jp6bquxhsqkazaoj.streamlit.app](https://ieee-frauddetection-ppb863jp6bquxhsqkazaoj.streamlit.app/)**, or run locally:
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser. Works immediately out-of-the-box with the bundled dataset & model artifacts (and automatically falls back to a synthetic generator if raw data is absent).

### 3. Run the End-to-End Training & Calibration Pipeline
```bash
# Fast smoke run (uses bundled sample / smaller tuning budget)
python scripts/run_pipeline.py --fast

# Full training run (place Kaggle train_transaction.csv & train_identity.csv in data/raw/)
python scripts/run_pipeline.py
```

### 4. Batch Score Transactions with SHAP Reason Codes
```bash
python scripts/batch_score.py --input data/processed/features.parquet --split test --reasons 3 --output scores.csv
```

### 5. Run the Test Suite (56 Automated Tests)
```bash
python -m pytest -v
```

### 6. Run via Docker
```bash
docker build -t fraudsentinel-ai .
docker run -d -p 8501:8501 --name fraudsentinel fraudsentinel-ai
```
Access the containerized dashboard at `http://localhost:8501`.

---

## 🛠️ Tech Stack
- **Modeling & Calibration:** Python 3.11+, LightGBM, scikit-learn (`ColumnTransformer`, `TimeSeriesSplit`, `IsotonicRegression`), pandas, NumPy, SciPy
- **Explainability & Monitoring:** SHAP (`TreeExplainer`), Population Stability Index (PSI), Expected Calibration Error (ECE), Brier Score
- **Application & Visualization:** Streamlit, Plotly, Matplotlib, Seaborn
- **Engineering & Deployment:** pytest (56 tests), Docker (`python:3.11-slim`), GitHub Actions CI, YAML-driven configuration
