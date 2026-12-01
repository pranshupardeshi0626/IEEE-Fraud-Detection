"""Tests for SQL risk analytics, point-in-time feature parity, and triage ROI queries."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fraud.features.engineering import (
    make_amount_features,
    make_entity_features,
    make_missingness_features,
    make_time_features,
)
from scripts.run_sql_analytics import build_sqlite_warehouse, run_sql_file

SQL_DIR = ROOT / "sql"


def test_eda_risk_analytics_queries_return_expected_schemas(raw_tables):
    trans_df, ident_df = raw_tables
    conn = build_sqlite_warehouse(trans_df, ident_df)
    try:
        results = run_sql_file(conn, SQL_DIR / "01_eda_risk_analytics.sql")
    finally:
        conn.close()

    expected_queries = {
        "product_and_card_exposure",
        "informative_missingness_risk",
        "daily_temporal_regime_trend",
        "device_email_risk_cohorts",
        "rapid_velocity_burst_risk",
    }
    assert set(results.keys()) == expected_queries
    for name, df in results.items():
        assert not df.empty, f"EDA query {name} returned no rows"

    assert {"ProductCD", "card_type", "fraud_rate_pct", "pct_of_total_fraud_usd"}.issubset(
        results["product_and_card_exposure"].columns
    )
    assert {"addr1_status", "identity_status", "fraud_rate_pct"}.issubset(
        results["informative_missingness_risk"].columns
    )
    assert {"day_index", "rolling_7d_fraud_rate_pct"}.issubset(
        results["daily_temporal_regime_trend"].columns
    )


def test_sql_feature_engineering_matches_python_pipeline(raw_tables, merged):
    """Verify causal SQL window-function features match Python feature engineering outputs."""
    trans_df, ident_df = raw_tables
    conn = build_sqlite_warehouse(trans_df, ident_df)
    try:
        sql_df = run_sql_file(conn, SQL_DIR / "02_feature_engineering.sql")["point_in_time_features"]
    finally:
        conn.close()

    # Align Python merged rows by TransactionID
    py_base = merged.sort_values(["TransactionDT", "TransactionID"], kind="stable").reset_index(drop=True)
    sql_aligned = sql_df.sort_values(["TransactionDT", "TransactionID"], kind="stable").reset_index(drop=True)
    assert np.array_equal(py_base["TransactionID"].to_numpy(), sql_aligned["TransactionID"].to_numpy())

    py_time = make_time_features(py_base)
    py_amt = make_amount_features(py_base)
    py_miss = make_missingness_features(py_base)
    py_ent = make_entity_features(py_base)

    assert np.array_equal(sql_aligned["hour_of_day"].to_numpy(), py_time["hour_of_day"].to_numpy())
    assert np.array_equal(sql_aligned["day_of_week"].to_numpy(), py_time["day_of_week"].to_numpy())
    assert np.array_equal(sql_aligned["amt_is_whole"].to_numpy(), py_amt["amt_is_whole"].to_numpy())
    assert np.array_equal(sql_aligned["has_identity"].to_numpy(), py_miss["has_identity"].to_numpy())
    assert np.array_equal(sql_aligned["addr1_missing"].to_numpy(), py_miss["addr1_missing"].to_numpy())
    assert np.array_equal(sql_aligned["dist1_missing"].to_numpy(), py_miss["dist1_missing"].to_numpy())

    assert np.array_equal(sql_aligned["prior_count"].to_numpy(), py_ent["prior_count"].to_numpy())
    assert np.allclose(
        sql_aligned["seconds_since_prev"].to_numpy(dtype=float),
        py_ent["seconds_since_prev"].to_numpy(dtype=float),
        equal_nan=True,
    )
    assert np.allclose(
        sql_aligned["prior_mean_amount"].to_numpy(dtype=float),
        py_ent["prior_mean_amount"].to_numpy(dtype=float),
        rtol=1e-5,
        equal_nan=True,
    )
    assert np.allclose(
        sql_aligned["amount_vs_prior_mean"].to_numpy(dtype=float),
        py_ent["amount_vs_prior_mean"].to_numpy(dtype=float),
        rtol=1e-5,
        equal_nan=True,
    )


def test_triage_audit_and_roi_queries(raw_tables):
    trans_df, ident_df = raw_tables
    rng = np.random.default_rng(42)
    sample = trans_df.tail(500).copy()
    raw_scores = np.where(sample["isFraud"] == 1, rng.uniform(0.35, 0.95, len(sample)), rng.uniform(0.001, 0.08, len(sample)))
    scores_df = pd.DataFrame(
        {
            "TransactionID": sample["TransactionID"].to_numpy(),
            "risk_score": raw_scores,
            "calibrated_probability": raw_scores,
            "review": raw_scores >= np.quantile(raw_scores, 0.99),
        }
    )

    conn = build_sqlite_warehouse(trans_df, ident_df, scores_df)
    try:
        results = run_sql_file(conn, SQL_DIR / "03_triage_audit_and_roi.sql")
    finally:
        conn.close()

    tier_df = results["risk_tier_breakdown"]
    roi_df = results["top_1pct_queue_and_roi"]

    assert not tier_df.empty
    assert np.isclose(tier_df["volume_share_pct"].sum(), 100.0, atol=0.1)
    assert len(roi_df) == 1
    assert roi_df.loc[0, "total_scored"] == 500
    assert roi_df.loc[0, "top1_reviewed"] == 5
    assert roi_df.loc[0, "net_savings_vs_no_model_usd"] > 0
