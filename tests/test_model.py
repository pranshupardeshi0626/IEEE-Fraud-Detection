"""Unit tests for model constructors, training, tuning, and artifact registry."""

import numpy as np
import pytest

from fraud.data.dataset import make_splits
from fraud.evaluation.evaluate import evaluate
from fraud.features.pipeline import (
    FeatureSpec,
    build_feature_frame,
    make_linear_preprocessor,
    make_tree_preprocessor,
)
from fraud.models.model import (
    fit_pipeline,
    flag_top_share,
    lgbm_params,
    list_models,
    load_model,
    make_lgbm,
    make_logistic,
    make_random_forest,
    save_model,
    score,
    tune_lgbm,
)


@pytest.fixture(scope="module")
def data(merged):
    spec = FeatureSpec.build(["V1", "V20", "V40"])
    frame = build_feature_frame(merged, spec)
    splits = make_splits(frame)
    return spec, splits["train"], splits["valid"]


def _xy(frame):
    return frame.drop(columns=["isFraud"]), frame["isFraud"]


def test_lgbm_params_follow_fast_mode_and_overrides():
    assert lgbm_params(fast=True)["n_estimators"] == 100
    assert lgbm_params(fast=False)["n_estimators"] == 300
    assert lgbm_params(fast=True, n_estimators=7)["n_estimators"] == 7


def test_logistic_baseline_beats_chance(data):
    spec, train, valid = data
    pipeline = fit_pipeline(make_linear_preprocessor(spec), make_logistic(), *_xy(train))
    scores = score(pipeline, _xy(valid)[0])
    assert evaluate(valid["isFraud"], scores, valid["TransactionAmt"])["roc_auc"] > 0.55


@pytest.mark.parametrize("builder", ["lgbm", "forest"])
def test_tree_models_fit_and_score(data, builder):
    spec, train, valid = data
    model = make_lgbm(fast=True) if builder == "lgbm" else make_random_forest(fast=True)
    pipeline = fit_pipeline(make_tree_preprocessor(spec), model, *_xy(train))
    scores = score(pipeline, _xy(valid)[0])
    assert scores.shape == (len(valid),) and ((scores >= 0) & (scores <= 1)).all()
    assert evaluate(valid["isFraud"], scores, valid["TransactionAmt"])["roc_auc"] > 0.55


def test_registry_round_trip_gives_identical_scores(data, tmp_path):
    spec, train, valid = data
    X_valid = _xy(valid)[0]
    pipeline = fit_pipeline(make_tree_preprocessor(spec), make_lgbm(fast=True), *_xy(train))
    save_model(pipeline, "demo", {"note": "test"}, directory=tmp_path)
    assert list_models(tmp_path) == ["demo"]
    loaded, metadata = load_model("demo", directory=tmp_path)
    assert metadata["note"] == "test"
    assert np.allclose(score(pipeline, X_valid), score(loaded, X_valid))


def test_loading_a_missing_model_gives_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model("nonexistent_model", directory=tmp_path)


def test_tuning_returns_settings_and_a_trial_table(data):
    spec, train, _ = data
    X, y = _xy(train)
    best, trials = tune_lgbm(make_tree_preprocessor(spec), X, y, fast=True)
    assert set(best) <= {"n_estimators", "num_leaves"}
    assert len(trials) == 3 and trials["mean_test_score"].notna().all()


def test_flag_top_share_flags_exactly_the_requested_share():
    scores = np.random.default_rng(0).random(1000)
    flagged = flag_top_share(scores, 0.05)
    assert flagged.sum() == 50 and scores[flagged].min() >= scores[~flagged].max()
