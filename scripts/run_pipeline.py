"""End-to-end fraud detection training and evaluation pipeline.

Usage:
    python scripts/run_pipeline.py                 # Full run on Kaggle dataset
    python scripts/run_pipeline.py --fast          # Lightweight run on sample/synthetic data
    python scripts/run_pipeline.py --skip-tuning   # Skip cross-validated hyperparameter search
"""

import argparse
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

# Add src to python path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--fast", action="store_true", help="use smaller settings for rapid execution")
    parser.add_argument("--skip-tuning", action="store_true", help="skip hyperparameter search")
    parser.add_argument("--rebuild", action="store_true", help="rebuild interim merged parquet cache")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.fast:
        os.environ["FRAUD_FAST"] = "1"

    import joblib
    import lightgbm
    import pandas as pd
    import sklearn

    from fraud.config import load_config, project_path
    from fraud.data.dataset import (
        build_interim,
        describe_splits,
        make_splits,
        validate_merged,
    )
    from fraud.evaluation.evaluate import (
        best_budget,
        brier,
        calibration_table,
        cost_curve,
        evaluate,
        expected_calibration_error,
        fit_calibrator,
        metrics_by_period,
    )
    from fraud.features.engineering import (
        blank_pattern_groups,
        select_representatives,
        v_columns,
    )
    from fraud.features.pipeline import (
        FeatureSpec,
        build_feature_frame,
        make_linear_preprocessor,
        make_tree_preprocessor,
        save_v_selected,
        split_xy,
    )
    from fraud.models.model import (
        fit_pipeline,
        make_lgbm,
        make_logistic,
        save_model,
        score,
        tune_lgbm,
    )
    from fraud.utils import get_logger, save_json, set_seed, timer

    log = get_logger()
    cfg = load_config()
    set_seed(cfg["project"]["random_state"])

    processed = project_path(cfg["paths"]["processed"])
    processed.mkdir(parents=True, exist_ok=True)

    # 1. Ingestion: load, left-join transaction + identity, run schema integrity check
    with timer("load and merge raw data", log):
        df = build_interim(force=args.rebuild)
    log.info("data integrity validation passed: %s", validate_merged(df))

    # 2. V-feature availability clustering and selection (TRAINING rows only to avoid leakage)
    raw_splits = make_splits(df)
    train_raw = raw_splits["train"]
    groups = blank_pattern_groups(train_raw, v_columns(train_raw))
    v_selected = select_representatives(train_raw, groups, sample_rows=100_000)
    save_v_selected(v_selected, processed / "v_selected.json")
    log.info(
        "%d V columns clustered into %d availability groups; selected %d representatives",
        len(v_columns(df)),
        len(groups),
        len(v_selected),
    )

    # 3. Feature engineering & chronological time split
    spec = FeatureSpec.build(v_selected)
    with timer("feature engineering", log):
        frame = build_feature_frame(df, spec)
    frame.to_parquet(processed / "features.parquet")
    del df, raw_splits, train_raw

    splits = make_splits(frame)
    log.info("chronological partitions summary:\n%s", describe_splits(splits))
    (X_train, y_train), (X_valid, y_valid), (X_test, y_test) = (
        split_xy(splits[k]) for k in ("train", "valid", "test")
    )
    amount_valid, amount_test = X_valid["TransactionAmt"], X_test["TransactionAmt"]

    # 4. Train baseline, default LightGBM, and tuned model (compared on VALIDATION only)
    fitted, results = {}, {}
    with timer("training logistic regression baseline", log):
        fitted["logistic"] = fit_pipeline(
            make_linear_preprocessor(spec), make_logistic(), X_train, y_train
        )
    with timer("training LightGBM classifier", log):
        fitted["lightgbm"] = fit_pipeline(
            make_tree_preprocessor(spec), make_lgbm(), X_train, y_train
        )

    best_params = {}
    if not args.skip_tuning:
        with timer("time-series CV hyperparameter tuning", log):
            best_params, trials = tune_lgbm(make_tree_preprocessor(spec), X_train, y_train)
        log.info("optimal hyperparameters found: %s", best_params)
        fitted["lightgbm_tuned"] = fit_pipeline(
            make_tree_preprocessor(spec), make_lgbm(**best_params), X_train, y_train
        )

    for name, pipeline in fitted.items():
        results[name] = evaluate(y_valid, score(pipeline, X_valid), amount_valid)

    comparison = pd.DataFrame(results).T.sort_values("pr_auc", ascending=False)
    log.info("validation model comparison:\n%s", comparison)
    winner = comparison.index[0]
    final = fitted[winner]

    # 5. Fit probability calibrator on validation predictions
    valid_scores = score(final, X_valid)
    calibrator = fit_calibrator(valid_scores, y_valid)

    # 6. Single final evaluation on untouched holdout test period
    test_scores = score(final, X_test)
    test_metrics = evaluate(y_test, test_scores, amount_test)
    by_period = metrics_by_period(y_test, test_scores, amount_test, n_slices=3)
    calibrated = calibrator.predict(test_scores)
    calibration = {
        "ece_before": expected_calibration_error(calibration_table(y_test, test_scores)),
        "ece_after": expected_calibration_error(calibration_table(y_test, calibrated)),
        "brier_before": brier(y_test, test_scores),
        "brier_after": brier(y_test, calibrated),
    }
    curve = cost_curve(y_test, test_scores, amount_test)
    cheapest = best_budget(curve)

    # 7. Persist artifacts and run metadata
    metadata = {
        "winner": winner,
        "best_params": best_params,
        "feature_groups": spec.active,
        "v_selected": v_selected,
        "input_columns": list(X_train.columns),
        "validation_metrics": results[winner],
        "test_metrics": test_metrics,
        "calibration": calibration,
        "cheapest_budget": float(cheapest["budget"]),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": {
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "lightgbm": lightgbm.__version__,
            "pandas": pd.__version__,
        },
    }
    save_model(final, "fraud_model", metadata)
    save_model(calibrator, "calibrator", {"fitted_on": "validation scores of fraud_model"})
    save_json(
        {
            "validation": results,
            "test": test_metrics,
            "by_period": by_period.to_dict("index"),
            "cost_curve": curve.to_dict("records"),
        },
        project_path("reports", "metrics.json"),
    )
    joblib.dump(comparison, project_path(cfg["paths"]["models"], "validation_comparison.joblib"))

    log.info("pipeline completed successfully. Champion model: %s", winner)
    log.info("holdout test metrics: %s", test_metrics)
    log.info(
        "cost-optimal review budget: %.1f%% of transactions (estimated savings: $%.2f)",
        cheapest["budget"] * 100,
        cheapest["savings"],
    )


if __name__ == "__main__":
    main()
