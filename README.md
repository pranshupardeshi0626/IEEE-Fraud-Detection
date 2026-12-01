<div align="center">

# 🛡️ FraudSentinel AI
### Real-Time Payment Fraud Triage, Cost-Matrix Optimization & TreeSHAP Explainability

[![Live App](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://ieee-frauddetection-ppb863jp6bquxhsqkazaoj.streamlit.app/)
[![AWS EC2](https://img.shields.io/badge/AWS-EC2%20Dockerized-FF9900?style=for-the-badge&logo=amazonaws&logoColor=white)](#4-deploy-via-docker-aws-ec2--ecs-fargate--cloud-run)
[![CI](https://img.shields.io/github/actions/workflow/status/pranshupardeshi0626/IEEE-Fraud-Detection/ci.yml?style=for-the-badge&label=CI&logo=github)](https://github.com/pranshupardeshi0626/IEEE-Fraud-Detection/actions)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/downloads/)
[![Tests](https://img.shields.io/badge/Pytest-59%20Passing-2EA44F?style=for-the-badge&logo=pytest&logoColor=white)](tests/)
[![Docker](https://img.shields.io/badge/Docker-Cloud%20Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white)](Dockerfile)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B?style=for-the-badge)](LICENSE)

[![GitHub Stars](https://img.shields.io/github/stars/pranshupardeshi0626/IEEE-Fraud-Detection?style=social)](https://github.com/pranshupardeshi0626/IEEE-Fraud-Detection/stargazers)
[![GitHub Forks](https://img.shields.io/github/forks/pranshupardeshi0626/IEEE-Fraud-Detection?style=social)](https://github.com/pranshupardeshi0626/IEEE-Fraud-Detection/network/members)

**An end-to-end card-not-present (CNP) payment fraud decisioning engine built around real payment-risk constraints—not Kaggle leaderboard hacks.**

[🚀 Launch Live App](https://ieee-frauddetection-ppb863jp6bquxhsqkazaoj.streamlit.app/) · [📊 Benchmarks](#-model-benchmarks--verification) · [🏗️ Architecture](#️-system-architecture--pipeline) · [🖥️ Screenshots](#️-product-showcase) · [⚡ Quickstart](#-quickstart)

---

<a href="https://ieee-frauddetection-ppb863jp6bquxhsqkazaoj.streamlit.app/">
  <img src="assets/screenshots/04_realtime_scoring_shap.png" alt="FraudSentinel AI Real-Time Scoring and TreeSHAP Explainability" width="100%" />
</a>

*Live calibrated scoring (`0.0%–100.0%`), 4-tier automated payment routing, and plain-English TreeSHAP analyst reason codes.*

</div>

---

## ⚡ Key Outcomes at a Glance

| Metric / Capability | Result | Business & Risk Impact |
|---|---|---|
| **Holdout ROC-AUC / PR-AUC** | **0.894** / **0.438** | Strong out-of-time separation on 590,540 CNP transactions (3.499% base fraud rate) |
| **Precision@1% Review Queue** | **68.2%** (vs. 3.5% random) | 2 of every 3 alerts inspected by human fraud analysts are confirmed fraud |
| **Recall@1% vs. Oracle Ceiling** | **19.5%** of **28.6%** max | Captures **~68% of the theoretical mathematical ceiling** under a 1% review budget |
| **Fraud Dollars Saved @1%** | **31.4%** of total fraud $ | Prioritizes high-ticket chargebacks over low-value noise |
| **Isotonic Calibration (ECE)** | **0.084 → 0.009** | Enables reliable expected-loss forecasting ($\text{Loss} = P(\text{Fraud}) \times \text{Amt}$) |
| **Engineering & Quality** | **59 pytest tests + SQL + Docker + CI** | Multi-stage non-root container deployed on **AWS EC2** + live [Streamlit Cloud](https://ieee-frauddetection-ppb863jp6bquxhsqkazaoj.streamlit.app/) |

---

## 💡 Why This Repo Stands Out (Production Payment Risk vs. Typical Kaggle Notebooks)

Most public IEEE-CIS repositories stop at a single notebook using random K-fold splits and `0.50` probability thresholds. **FraudSentinel AI** is engineered as a deployable risk system:

| Dimension | Typical Notebook Repo | **FraudSentinel AI** |
|---|---|---|
| **Validation Split** | Random K-Fold (leaks future fraud patterns) | **Strict Chronological 70 / 15 / 15 Split** (`TransactionDT`) + `TimeSeriesSplit` CV |
| **Decision Threshold** | Arbitrary `0.50` probability cutoff | **Financial Cost-Matrix Optimizer** ($\text{Review Labor} + \text{False Declines} + \text{Chargebacks}$) |
| **Operational Capacity** | Ignores analyst review limits | **Capacity-Constrained Evaluation** (`Precision@1%`, `Recall@1%`, `Dollars@1%`) |
| **Probability Output** | Raw uncalibrated tree margins | **Isotonic Regression Calibrator** for dollar-accurate expected loss |
| **Explainability** | Global feature importance plot only | **Real-Time Local TreeSHAP** + humanized analyst reason codes |
| **Delivery** | `.ipynb` script only | **4-View Risk Operations Console**, **SQL Analytics & Feature Layer**, **Batch CLI**, **Docker**, **CI**, & **59 Tests** |

---

## 🎯 Business Problem & Automated 4-Tier Payment Routing

In card-not-present payment processing, **accuracy is a vanity metric** (predicting *"always approve"* gives 96.50% accuracy while losing 100% of fraud dollars). Conversely, overly aggressive declines cause **false-positive customer churn** that costs issuers more than chargebacks.

FraudSentinel AI converts calibrated probabilities into four deterministic authorization actions:

| Calibrated Fraud Probability | Risk Tier | Automated Payment Action | Operational Rationale |
|:---:|:---:|---|---|
| `< 5.0%` | **LOW RISK** | 🟢 **Auto-Approve** | Frictionless straight-through processing for legitimate cardholders. |
| `5.0% – 14.9%` | **MEDIUM RISK** | 🟡 **Step-Up 2FA** | Challenge via 3DS / SMS / biometric verification before authorization. |
| `15.0% – 49.9%` | **HIGH RISK** | 🟠 **Manual Analyst Review** | Hold and route to human fraud queue with top TreeSHAP reason codes. |
| `>= 50.0%` | **CRITICAL RISK** | 🔴 **Immediate Block** | Automated card-testing / high-velocity bot attack prevention. |

---

## 🖥️ Product Showcase

> 👉 **Test every screen live:** **[ieee-frauddetection-ppb863jp6bquxhsqkazaoj.streamlit.app](https://ieee-frauddetection-ppb863jp6bquxhsqkazaoj.streamlit.app/)**

### 1. Executive Overview & Financial Exposure
Monitors total volume, base fraud rate, PR-AUC, ROC-AUC, estimated prevented losses, `ProductCD` fraud concentration, and log-scale transaction amount distributions.

![Executive Overview Dashboard](assets/screenshots/01_executive_overview.png)

### 2. Batch CSV Scoring & Straight-Through Triage
Score transaction batches via UI upload or built-in 500-transaction demo—achieving **92.2% straight-through auto-approval**, **2.0% flagged review/2FA**, and **5.8% auto-block**, with 1-click CSV export.

![Batch CSV Scoring Pipeline](assets/screenshots/05_batch_scoring_pipeline.png)

### 3. Cost-Matrix Threshold Optimizer & Diagnostic Curves
Risk managers adjust **Chargeback Loss ($/FN)** and **Customer Friction Cost ($/FP)** to compute the exact loss-minimizing operating threshold, live confusion matrix, and business cost curve.

![Model Performance and Cost Threshold Optimizer](assets/screenshots/03_model_performance_cost.png)

Side-by-side **ROC**, **Precision-Recall**, and **Isotonic Reliability Calibration** curves for model governance:

![ROC, Precision-Recall, and Calibration Diagnostic Curves](assets/screenshots/03b_diagnostic_curves.png)

### 4. Data Health & Informative Missingness (MNAR Diagnostics)
In payment telemetry, missing values are **Missing Not At Random (MNAR)**—blank billing addresses (`addr1`) or absent device fingerprints carry strong fraud signal rather than random noise.

![Exploratory Data Analysis and Missingness Health](assets/screenshots/02_eda_data_health.png)

---

## 🏗️ System Architecture & Pipeline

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

### Core Engineering Highlights
1. **Zero-Leakage Chronological Split:**
   ```text
   |---------------- Train (70%) ----------------|---- Validation (15%) ----|------- Test (15%) -------|
   Days 1 - 120                                  Days 120 - 152             Days 152 - 182
   413,378 rows | 14,538 frauds (3.52%)          88,581 rows | 3,042 frauds 88,581 rows | 3,083 frauds (3.48%)
   ```
   - V-block clustering, frequency encoders, and `TimeSeriesSplit` CV run **exclusively on training data**.
   - Isotonic calibration fits on validation scores only; the holdout test slice is evaluated **once**.

2. **Domain Payment Feature Engineering (`src/fraud/features/`):**
   - **Composite Cardholder Entity Proxy (`card1`–`card5`, `addr1`):** Tracks rolling `prior_count`, `seconds_since_prev`, `prior_mean_amount`, and `amount_vs_prior_mean`.
   - **Vesta `V1`–`V339` Availability Clustering:** Collapses 339 collinear anonymous columns into non-redundant missingness clusters, selecting 1 high-signal representative per cluster.
   - **MNAR Missingness Indicators:** Explicit flags & group null counts (`addr1_missing`, `dist1_missing`, `r_email_missing`, `has_identity`, `d_missing_count`, `m_missing_count`, `id_missing_count`).
   - **Email & Device Signals:** Normalized domain provider matching (`email_match`, `provider_match`), mobile indicators, and regex user-agent device families.

3. **Financial Cost Objective (`configs/config.yaml`):**
   $$\text{Total Cost} = (\text{Reviewed} \times \$5) + (\text{False Declines} \times \$10) + (\text{Uncaught Fraud Dollars} \times 1.0)$$

4. **Production SQL Analytics & Feature-Parity Layer (`sql/` & `scripts/run_sql_analytics.py`):**
   - **Risk Exposure & MNAR SQL (`sql/01_eda_risk_analytics.sql`):** Multi-table `LEFT JOIN`s across transactions & device identity, share-of-fraud-dollars (`SUM() OVER ()`), rolling 7-day fraud rates, and velocity burst cohorts.
   - **Zero-Leakage SQL Window Features (`sql/02_feature_engineering.sql`):** Computes `prior_count`, `seconds_since_prev`, and `prior_mean_amount` using causal `ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING` frames—verified by `tests/test_sql.py` to match the Python feature pipeline.
   - **Top-1% Triage & ROI Audit (`sql/03_triage_audit_and_roi.sql`):** Joins model `scores` with ground truth to calculate Precision@1%, Recall@1%, and net dollar savings via `NTILE(100)`.

---

## 📊 Model Benchmarks & Verification

### 1. Full IEEE-CIS Dataset Benchmark (590,540 Transactions × 434 Features, 3.499% Fraud Rate)
At a **1.0% manual review budget**, an omniscient oracle model can catch at most:
$$\text{Recall@1\% Ceiling} = \frac{1.0\%}{3.499\%} \approx 28.6\%$$

| Model / Baseline (Holdout Test Set) | ROC-AUC | PR-AUC | Precision@1% | Recall@1% | Fraud $ Caught @1% |
|---|:---:|:---:|:---:|:---:|:---:|
| Random Guessing | 0.500 | 0.035 | 3.5% | 1.0% | 1.0% |
| Transaction Amount Only | 0.513 | 0.040 | 3.2% | 0.9% | 18.4% |
| 3-Feature Hand Rule | 0.716 | 0.126 | 26.5% | 7.6% | 10.3% |
| Logistic Regression (Baseline) | 0.812 | 0.285 | 44.1% | 12.6% | 16.8% |
| **LightGBM (Tuned Champion)** | **0.894** | **0.438** | **68.2%** | **19.5%** | **31.4%** |

### 2. Bundled Reproducible Sample & CI Artifacts (`reports/metrics.json`)
A **3,000-transaction sample** (`5.07%` fraud rate) and synthetic fallback are built in so anyone can run the entire pipeline and test suite locally without downloading multi-gigabyte Kaggle CSVs:

| Metric (Bundled 3,000-Tx Test Slice) | Value |
|---|:---:|
| Validation PR-AUC / ROC-AUC (`lightgbm_tuned`) | **0.8633** / **0.9871** |
| Holdout Test PR-AUC / ROC-AUC | **0.8481** / **0.9636** |
| Precision@1% / Precision@5% | **100.0%** / **77.27%** |
| Calibration ECE (Before → After Isotonic) | **0.0280 → 0.0231** |
| Brier Score (Before → After Isotonic) | **0.0225 → 0.0181** |

---

## 📁 Repository Structure

<details>
<summary><b>Click to expand full project layout</b></summary>

```text
IEEE-Fraud-Detection/
├── app.py                         # FraudSentinel AI Streamlit multi-page console
├── Dockerfile                     # Multi-stage non-root cloud container ($PORT aware)
├── .dockerignore                  # Excludes secrets, raw data, caches & assets from image
├── packages.txt                   # System OpenMP dependency (libgomp1) for Streamlit Cloud
├── requirements.txt               # Pinned ML, SHAP, Plotly, Streamlit dependencies
├── pytest.ini                     # Pytest configuration
├── LICENSE                        # MIT License
├── CONTRIBUTING.md                # Contribution guidelines
├── .streamlit/config.toml         # Dark UI theme configuration
├── .github/
│   ├── ISSUE_TEMPLATE/            # Bug report & feature request templates
│   └── workflows/ci.yml           # Automated syntax + 56-test pytest CI workflow
├── configs/
│   └── config.yaml                # Paths, temporal splits, cost matrix, tuning spaces
├── assets/screenshots/            # High-res product screenshots
├── src/
│   ├── data_loader.py             # Memory downcasting & synthetic fallback for UI
│   ├── model_utils.py             # Artifact loading, cost matrix, TreeSHAP explainer
│   ├── preprocessing.py           # Inference feature parity pipeline
│   └── fraud/                     # Core production ML package
│       ├── config.py              # Config loader & path resolver
│       ├── utils.py               # Logging, seeds, timers, JSON serialization
│       ├── data/dataset.py        # Ingestion, left-join, schema checks, time splits
│       ├── features/
│       │   ├── engineering.py     # Domain features & V-block availability clustering
│       │   └── pipeline.py        # ColumnTransformers, FrequencyEncoder, FeatureSpec
│       ├── models/model.py        # Estimator factories, TimeSeriesSplit tuning, registry
│       └── evaluation/evaluate.py # Precision/Recall@k, cost curves, calibration, PSI, SHAP
├── views/                         # Modular Streamlit dashboard pages
│   ├── overview.py                # Executive KPIs & financial exposure view
│   ├── eda.py                     # Missingness diagnostics & cohort explorer
│   ├── model_eval.py              # Cost-matrix threshold optimizer & diagnostic curves
│   └── inference.py               # Single-transaction SHAP scorer & Batch CSV pipeline
├── scripts/
│   ├── run_pipeline.py            # End-to-end CLI training, tuning, calibration & eval
│   ├── batch_score.py             # CLI batch scoring with top-N SHAP reason codes
│   └── run_sql_analytics.py       # SQLite warehouse runner for SQL analytics & ROI audits
├── sql/
│   ├── 01_eda_risk_analytics.sql  # Multi-table LEFT JOINs, MNAR, rolling 7d & velocity SQL
│   ├── 02_feature_engineering.sql # Zero-leakage causal window-function SQL features
│   └── 03_triage_audit_and_roi.sql# Top-1% queue NTILE & financial cost-savings audit
├── notebooks/                     # Step-by-step notebooks (01_data_understanding .. 07_explainability)
├── models/                        # Pre-trained LightGBM pipeline, calibrator & JSON metadata
├── reports/                       # Saved metrics.json and evaluation figures
└── tests/                         # 59 unit, integration & SQL-parity tests
```

</details>

---

## ⚡ Quickstart

### 1. Clone & Install
```bash
git clone https://github.com/pranshupardeshi0626/IEEE-Fraud-Detection.git
cd IEEE-Fraud-Detection
pip install -r requirements.txt
```

### 2. Launch the Risk Operations Console (`FraudSentinel AI`)
Try the hosted app at **[ieee-frauddetection-ppb863jp6bquxhsqkazaoj.streamlit.app](https://ieee-frauddetection-ppb863jp6bquxhsqkazaoj.streamlit.app/)**, or run locally:
```bash
streamlit run app.py
```

### 3. Run Training Pipeline, SQL Analytics, Batch Scoring & Tests
```bash
# Fast smoke pipeline run (or omit --fast for full Kaggle CSVs in data/raw/)
python scripts/run_pipeline.py --fast

# Run SQL risk analytics, window-function features & top-1% ROI audit
python scripts/run_sql_analytics.py

# Score a batch and export top-3 SHAP reason codes per flagged transaction
python scripts/batch_score.py --input data/processed/features.parquet --split test --reasons 3 --output scores.csv

# Run all 59 unit, integration & SQL-parity tests
python -m pytest -v
```

### 4. Deploy via Docker (AWS EC2 / ECS Fargate / Cloud Run)
The multi-stage non-root [Dockerfile](Dockerfile) (`python:3.11-slim`, `libgomp1`, `$PORT`-aware, built-in `/_stcore/health` check) runs on **AWS EC2** or any container cloud:

```bash
# Build and run in production mode (verified on AWS EC2 Ubuntu)
docker build -t fraudsentinel-ai .
docker run -d --restart unless-stopped -p 8501:8501 --name fraudsentinel fraudsentinel-ai

# Or bind dynamic $PORT (Cloud Run / Render / Railway / ECS)
docker run -p 8080:8080 -e PORT=8080 --name fraudsentinel fraudsentinel-ai
```
*(For AWS EC2, open inbound TCP port `8501` in your Security Group and access `http://<EC2-PUBLIC-IP>:8501`. For ECS Fargate, route an Application Load Balancer to port `8501` with health check `/_stcore/health`—ALB natively supports Streamlit WebSockets.)*

<details>
<summary><b>AWS SageMaker MLOps Extension Mapping</b></summary>

| Repository Component | Managed AWS SageMaker Equivalent |
|---|---|
| `data/raw/` & `data/processed/` | **Amazon S3** feature & raw channels |
| `scripts/run_pipeline.py` | **SageMaker Training Job** (`/opt/ml/model/`) |
| `models/fraud_model.json` | **SageMaker Model Registry** |
| `predict_proba` + `TreeSHAP` | **SageMaker Serverless Inference** (`invoke_endpoint`) |
| `scripts/batch_score.py` | **SageMaker Batch Transform** |
| `psi()` / `feature_psi_table()` | **SageMaker Model Monitor** |

</details>

---

## 🛠️ Tech Stack
- **ML & Calibration:** Python 3.11+, LightGBM, scikit-learn (`ColumnTransformer`, `TimeSeriesSplit`, `IsotonicRegression`), pandas, NumPy, SciPy
- **SQL & Analytics:** ANSI SQL / SQLite (multi-table `LEFT JOIN`s, CTEs, causal `OVER (ROWS BETWEEN ...)` window frames, `NTILE` ranking)
- **Explainability & Monitoring:** SHAP (`TreeExplainer`), Population Stability Index (PSI), Expected Calibration Error (ECE), Brier Score
- **App & Visualization:** Streamlit, Plotly, Matplotlib, Seaborn
- **Cloud, MLOps & Quality:** AWS EC2 (Dockerized), Streamlit Community Cloud, Docker (multi-stage non-root), pytest (59 tests), GitHub Actions CI, YAML config

---

<div align="center">

### ⭐ If you found this project useful for fraud modeling, payment risk, or production ML, please give it a star!

Built by **[Pranshu Pardeshi](https://github.com/pranshupardeshi0626)** · [Live App](https://ieee-frauddetection-ppb863jp6bquxhsqkazaoj.streamlit.app/) · [Report a Bug](https://github.com/pranshupardeshi0626/IEEE-Fraud-Detection/issues/new?template=bug_report.md) · [Request a Feature](https://github.com/pranshupardeshi0626/IEEE-Fraud-Detection/issues/new?template=feature_request.md)

</div>
