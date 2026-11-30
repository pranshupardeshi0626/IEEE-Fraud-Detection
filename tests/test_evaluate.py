"""Unit tests for metrics, business cost optimization, probability calibration, PSI, SHAP, and statistical helpers."""

import numpy as np
import pandas as pd
import pytest

from fraud.data.dataset import make_splits
from fraud.evaluation.evaluate import (
    best_budget,
    blank_vs_present,
    brier,
    calibration_table,
    chi_square_cramers_v,
    cost_at_budget,
    cost_curve,
    describe_feature,
    evaluate,
    expected_calibration_error,
    feature_importance,
    feature_psi_table,
    fit_calibrator,
    metrics_by_period,
    psi,
    rate_table,
    raw_name,
    reason_codes,
    shap_for,
    shap_importance,
    top_k_report,
    two_proportion_ztest,
    univariate_auc,
    wilson_interval,
)
from fraud.features.pipeline import (
    FeatureSpec,
    build_feature_frame,
    make_linear_preprocessor,
    make_tree_preprocessor,
)
from fraud.models.model import fit_pipeline, make_lgbm, make_logistic

COSTS = {"review_cost_per_alert": 5.0, "false_decline_cost": 10.0, "fraud_cost_multiplier": 1.0}


# =====================================================================
# Headline Metrics Tests
# =====================================================================

def test_value_and_recall_hand_calculated():
    y = [1, 0, 1, 0]
    score = [0.9, 0.8, 0.1, 0.2]
    amount = [100, 10, 300, 5]
    m = top_k_report(y, score, amount, k=0.25)
    assert m["recall@25%"] == 0.5
    assert m["precision@25%"] == 1.0
    assert m["dollars@25%"] == 0.25


def test_perfect_score_is_perfect():
    y = np.array([1] * 50 + [0] * 950)
    m = evaluate(y, y.astype(float), np.ones(1000), budgets=[0.05])
    assert m["roc_auc"] == 1.0 and m["recall@5%"] == 1.0 and m["precision@5%"] == 1.0


def test_random_score_is_near_chance():
    rng = np.random.default_rng(0)
    y = (rng.random(20_000) < 0.035).astype(int)
    m = evaluate(y, rng.random(20_000), np.ones(20_000), budgets=[0.01])
    assert abs(m["roc_auc"] - 0.5) < 0.03
    assert abs(m["pr_auc"] - 0.035) < 0.02


def test_recall_cannot_exceed_the_budget_ceiling():
    y = np.array([1] * 50 + [0] * 950)
    m = top_k_report(y, y.astype(float), np.ones(1000), k=0.01)
    assert m["recall@1%"] == 0.2


def test_metrics_by_period_returns_one_row_per_slice():
    rng = np.random.default_rng(1)
    y = (rng.random(3000) < 0.05).astype(int)
    out = metrics_by_period(y, rng.random(3000), np.ones(3000), n_slices=3)
    assert len(out) == 3 and out["rows"].sum() == 3000


# =====================================================================
# Cost Analysis & Calibration Tests
# =====================================================================

def test_cost_at_budget_hand_calculated():
    y = [1, 0, 0, 1, 0]
    score = [0.9, 0.8, 0.3, 0.2, 0.1]
    amount = [100, 20, 10, 40, 5]
    out = cost_at_budget(y, score, amount, budget=0.4, costs=COSTS)
    assert out["reviewed"] == 2 and out["frauds_caught"] == 1
    assert out["review_cost"] == 10.0
    assert out["friction_cost"] == 10.0
    assert out["missed_fraud_cost"] == 40.0
    assert out["total_cost"] == 60.0 and out["no_model_cost"] == 140.0 and out["savings"] == 80.0


def test_a_good_model_has_a_cheapest_budget_below_the_no_model_cost():
    rng = np.random.default_rng(0)
    y = (rng.random(20_000) < 0.04).astype(int)
    score = y * 0.6 + rng.random(20_000) * 0.7
    curve = cost_curve(
        y, score, np.full(20_000, 100.0), budgets=[0.005, 0.02, 0.05, 0.2, 0.5], costs=COSTS
    )
    best = best_budget(curve)
    assert best["total_cost"] < best["no_model_cost"]
    assert best["budget"] < 0.5


def test_calibration_table_and_error_for_a_calibrated_score():
    rng = np.random.default_rng(0)
    p = rng.random(50_000) * 0.2
    y = (rng.random(50_000) < p).astype(int)
    table = calibration_table(y, p, n_bins=10)
    assert expected_calibration_error(table) < 0.01


def test_isotonic_calibrator_fixes_an_overconfident_score_and_keeps_the_order():
    rng = np.random.default_rng(1)
    true_p = rng.random(30_000) * 0.1
    y = (rng.random(30_000) < true_p).astype(int)
    overconfident = np.clip(true_p * 5, 0, 1)
    fixed = fit_calibrator(overconfident, y).predict(overconfident)
    assert brier(y, fixed) < brier(y, overconfident)
    assert (np.diff(fixed[np.argsort(overconfident)]) >= -1e-12).all()


# =====================================================================
# Population Stability Index (PSI) Tests
# =====================================================================

def test_psi_is_zero_for_identical_samples_and_large_for_a_shift():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 20_000)
    assert psi(a, rng.normal(0, 1, 20_000)) < 0.05
    assert psi(a, rng.normal(2, 1, 20_000)) > 0.25


def test_psi_counts_blanks_as_a_bin():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 10_000)
    b = a.copy()
    b[:5000] = np.nan
    assert psi(a, b) > 0.25


def test_feature_psi_table_sorts_largest_shift_first():
    rng = np.random.default_rng(0)
    ref = pd.DataFrame({"x": rng.normal(0, 1, 5000), "y": rng.normal(0, 1, 5000)})
    new = pd.DataFrame({"x": rng.normal(0, 1, 5000), "y": rng.normal(3, 1, 5000)})
    table = feature_psi_table(ref, new, ["x", "y"])
    assert table.iloc[0]["feature"] == "y" and table.iloc[0]["status"] == "large shift"


# =====================================================================
# Explainability & Statistical Helpers Tests
# =====================================================================

@pytest.fixture(scope="module")
def fitted(merged):
    spec = FeatureSpec.build(["V1", "V20"])
    splits = make_splits(build_feature_frame(merged, spec))
    train, valid = splits["train"], splits["valid"]
    pipeline = fit_pipeline(
        make_tree_preprocessor(spec),
        make_lgbm(fast=True),
        train.drop(columns=["isFraud"]),
        train["isFraud"],
    )
    return pipeline, valid.drop(columns=["isFraud"])


def test_names_are_translated_to_plain_language():
    assert raw_name("num__TransactionAmt") == "TransactionAmt"
    assert "credit" in describe_feature("cat__card6").lower()
    assert "provider" in describe_feature("num__V12").lower() or "vesta" in describe_feature("num__V12").lower()


def test_feature_importance_is_sorted_and_covers_all_inputs(fitted):
    pipeline, _ = fitted
    importance = feature_importance(pipeline)
    assert importance.is_monotonic_decreasing
    assert len(importance) == len(pipeline.named_steps["prep"].get_feature_names_out())


def test_shap_values_have_one_column_per_feature(fitted):
    pipeline, X = fitted
    values, matrix, _ = shap_for(pipeline, X, n_rows=200)
    assert values.shape == matrix.shape
    assert shap_importance(values, matrix).iloc[0] >= shap_importance(values, matrix).iloc[-1]


def test_reason_codes_give_readable_reasons(fitted):
    pipeline, X = fitted
    codes = reason_codes(pipeline, X.head(5), top_n=2)
    assert list(codes.columns) == ["score", "reason_1", "reason_2"]
    assert codes["reason_1"].str.contains("value:").all()


def test_wilson_interval_contains_the_rate():
    low, high = wilson_interval(350, 10_000)
    assert low < 0.035 < high


def test_chi_square_and_two_prop_tests():
    rng = np.random.default_rng(0)
    n = 5000
    group = rng.choice(["a", "b"], n)
    fraud = (rng.random(n) < np.where(group == "a", 0.15, 0.02)).astype(int)
    df = pd.DataFrame({"g": group, "isFraud": fraud})
    result = chi_square_cramers_v(df, "g")
    assert result["p_value"] < 0.001 and result["cramers_v"] > 0.1
    assert two_proportion_ztest(150, 1000, 20, 1000)["p_value"] < 0.001
