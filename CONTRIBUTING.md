# Contributing to FraudSentinel AI

Thank you for your interest in improving **FraudSentinel AI**! Contributions around feature engineering, model calibration, cost optimization, and Streamlit dashboard UX are welcome.

## Local Development Setup

```bash
git clone https://github.com/pranshupardeshi0626/IEEE-Fraud_Detection.git
cd IEEE-Fraud_Detection
pip install -r requirements.txt
```

## Running Tests & App Locally

```bash
# Run the full test suite (56 tests)
python -m pytest -v

# Run smoke pipeline
python scripts/run_pipeline.py --fast

# Launch interactive dashboard
streamlit run app.py
```

## Guidelines

1. Keep train/validation/test splits strictly chronological (`TransactionDT`)—never introduce future data leakage.
2. Add or update unit tests in `tests/` for any changes to feature engineering, modeling, or evaluation metrics.
3. Ensure `python -m pytest -q` passes before opening a Pull Request.
