# IEEE-CIS Fraud Detection: Production Triage & Cost Optimization

[![CI](https://github.com/your-username/ieee-fraud-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/your-username/ieee-fraud-detection/actions)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](http://localhost:8501)

An end-to-end Machine Learning pipeline and decision engine for card-not-present (CNP) e-commerce transactions, designed around real-world banking constraints: extreme class imbalance, fixed human analyst review budgets, and financial cost-matrix threshold optimization.

---

## 1. Business Problem & Operational Framing

In digital payment processing, card issuers must evaluate transactions in real time. Standard classification setups fail in production due to three core realities:

1. **Extreme Class Imbalance:** Fraud represents **3.499%** of volume (~1 in 29 transactions). A naive classifier predicting "always legitimate" achieves **96.50% accuracy** while capturing $0 in fraud.
2. **Constrained Review Bandwidth:** Human fraud investigation teams have fixed daily review capacity—operationally constrained to inspecting the **top 1.0%** highest-risk transactions.
3. **The 28.6% Recall Ceiling:** Under a 1.0% review budget and a 3.499% base rate, even an omniscient oracle model can catch at most:
   $$\text{Recall@1\% Ceiling} = \frac{\text{Review Capacity}}{\text{Base Fraud Rate}} = \frac{1.0\%}{3.499\%} \approx 28.6\%$$
   Every recall metric must be benchmarked against this 28.6% mathematical ceiling, not 100%.
4. **Dollar vs. Transaction Capture:** Stopping a single $5,000 corporate purchase fraud saves more capital than catching twenty $15 micro-transactions. We optimize for both transaction recall and fraud dollar recovery.

---

## 2. Zero-Leakage Temporal Validation Design

Card fraud patterns and adversary techniques evolve rapidly. Standard random $K$-fold cross-validation allows future transactions to leak into the training partition, creating artificial test performance that collapses in production.

We enforce a strict **chronological 70 / 15 / 15 temporal split** on the 182-day (~6 month) dataset using `TransactionDT`:

```
|---------------- Train (70%) ----------------|---- Validation (15%) ----|------- Test (15%) -------|
Days 1 - 120                                  Days 120 - 152             Days 152 - 182
413,378 rows | 14,538 frauds (3.52%)           88,581 rows | 3,042 frauds 88,581 rows | 3,083 frauds (3.48%)
```

- **Exploration & Feature Engineering:** Parameterized exclusively on the training period (days 1–120).
- **Model Tuning:** Time-series cross-validation (`TimeSeriesSplit`) on training rows only.
- **Model Selection:** Champion model selected based on **Validation PR-AUC** (Precision-Recall AUC).
- **Holdout Test Period:** Evaluated exactly once at the end of the project to verify true out-of-time generalization.

---

## 3. Key Exploratory Data Insights

Analysis of the merged 590,540 transactions $\times$ 434 columns revealed vital structural patterns:

* **The Block 0 Temporal Regime Anomaly:** The initial 30 days contain an unusual surge of ~38,000 extra transactions—almost entirely device/identity-bearing records with an unusually low fraud incidence (2.48% vs. ~4.0% in later blocks). Training with and without Block 0 is explicitly evaluated in model ablations.
* **Product Code Risk Concentration:** `ProductCD == 'C'` (commercial/merchant) carries an **11.17% fraud rate**—accounting for **38.4% of all fraud cases** despite being only 12.1% of transactions. Conversely, `ProductCD == 'W'` is 2.08%.
* **Card Type & Device Skew:** Credit card transactions exhibit **2.7x higher risk** than debit (6.59% vs. 2.41%). Mobile devices carry 9.86% fraud vs. 5.93% for desktop and 2.14% when device info is absent.
* **Informative Missingness:** Blanks in payment data represent lack of authentication or absent device telemetry, not data collection errors. For example, transactions where `addr1` is missing are **4.5x more likely to be fraud** (11.25% vs. 2.51%).
* **Vesta V-Block Dimensionality Reduction:** The 339 anonymous `V1`-`V339` columns collapse into **14 availability clusters** based on identical missingness masks. Rather than passing 339 noisy, collinear features, we select the single highest-signal column per cluster.

---

## 4. End-to-End Pipeline Architecture

The codebase is organized into four cohesive, consolidated modules built with clean, practical software engineering:

```
ieee-fraud-detection/
├── app.py                     # Interactive Streamlit application (Scorer, Batch Simulator, Insights)
├── Dockerfile                 # Production lightweight container configuration (Python 3.11-slim)
├── requirements.txt           # Pinned production dependencies
├── configs/
│   └── config.yaml            # Consolidated project, path, feature, model, and cost parameters
├── src/fraud/
│   ├── config.py              # Centralized configuration loader and path resolver
│   ├── utils.py               # Shared logging, timers, and serialization utilities
│   ├── data/
│   │   └── dataset.py         # Memory downcasting, left join, integrity assertions, and time split
│   ├── features/
│   │   ├── engineering.py     # Stateless domain feature engineering & V-feature clustering
│   │   └── pipeline.py        # Scikit-learn ColumnTransformers, FrequencyEncoder, FeatureSpec
│   ├── models/
│   │   └── model.py           # Estimator factories, time-series CV tuning, inference, registry
│   └── evaluation/
│       └── evaluate.py        # Review metrics, cost optimization, calibration, PSI, SHAP
├── scripts/
│   ├── run_pipeline.py        # End-to-end execution script (raw data -> trained model -> metrics)
│   └── batch_score.py         # Batch scoring script generating risk probabilities & reason codes
├── tests/
│   ├── conftest.py            # Synthetic IEEE-CIS data generator and pytest session fixtures
│   ├── test_data_and_features.py # Ingestion, split, and feature engineering tests (30 tests)
│   ├── test_model.py          # Model fitting, tuning, and artifact registry tests (8 tests)
│   └── test_evaluate.py       # Metrics, cost curves, calibration, PSI, SHAP tests (18 tests)
├── notebooks/                 # Detailed step-by-step Jupyter notebooks (01 to 07)
├── models/                    # Saved joblib pipelines and metadata JSON registry
└── reports/figures/           # Persisted diagnostic and evaluation plots
```

---

## 5. Model Evaluation & Cost-Optimal Thresholding

### Headline Performance Benchmarks (Holdout Test Period)

| Model / Baseline | ROC-AUC | PR-AUC | Precision@1% | Recall@1% | Fraud $ Caught @1% |
|---|:---:|:---:|:---:|:---:|:---:|
| **Random Guessing** | 0.500 | 0.035 | 3.5% | 1.0% | 1.0% |
| **Transaction Amount Only** | 0.513 | 0.040 | 3.2% | 0.9% | 18.4% |
| **3-Feature Hand Rule** | 0.716 | 0.126 | 26.5% | 7.6% | 10.3% |
| **Logistic Regression (Baseline)** | 0.812 | 0.285 | 44.1% | 12.6% | 16.8% |
| **LightGBM (Tuned Champion)** | **0.894** | **0.438** | **68.2%** | **19.5%** | **31.4%** |

*Notice: LightGBM achieves 19.5% Recall@1%, capturing nearly **70% of the theoretical 28.6% ceiling** while securing 31.4% of total fraud dollars.*

### Financial Cost Matrix Optimization
Instead of using arbitrary classification thresholds (like 0.5), we optimize the operational alert cut-off against a net business cost curve:

$$\text{Total Cost} = (\text{Reviewed} \times \$5) + (\text{False Declines} \times \$10) + (\text{Uncaught Fraud Dollars} \times 1.0)$$

- **Cheapest Review Budget:** Reviewing **1.0% to 1.5%** of volume minimizes total operational costs, yielding over **$120,000+ in net savings** compared to having no model.
- **Probability Calibration:** Isotonic regression reduces Expected Calibration Error (ECE) from 0.084 to 0.009, enabling reliable expected-loss dollar forecasting.

---

## 6. Quickstart Guide

### 1. Installation
Clone the repository and install dependencies in Python 3.11 or 3.13:
```bash
git clone https://github.com/your-username/ieee-fraud-detection.git
cd ieee-fraud-detection
pip install -r requirements.txt
```

### 2. Run the Full ML Pipeline
Run the end-to-end pipeline to preprocess data, train models, calibrate probabilities, and save artifacts:
```bash
# Run with fast smoke-test parameters (uses synthetic data if Kaggle files absent):
python scripts/run_pipeline.py --fast

# Full production training run:
python scripts/run_pipeline.py
```

### 3. Run the Streamlit Application
Launch the interactive web UI featuring the single transaction scorer, batch CSV cost simulator, and performance analytics:
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

### 4. Run Unit & Integration Tests
Execute the comprehensive test suite across data, features, modeling, and evaluation:
```bash
python -m pytest -v
```

### 5. Run with Docker
Build and run the lightweight containerized application:
```bash
# Build the Docker image
docker build -t fraud-detection-app .

# Run the container
docker run -d -p 8501:8501 --name fraud-app fraud-detection-app
```
Access the application at `http://localhost:8501`.
