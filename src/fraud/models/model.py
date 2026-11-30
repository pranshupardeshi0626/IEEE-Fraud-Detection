"""Model training, hyperparameter tuning with time-series CV, scoring, and registry management."""

from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline

from fraud.config import load_config, load_model_config, project_path
from fraud.utils import load_json, save_json


def _is_fast(fast: bool | None) -> bool:
    """Determine whether fast mode is active via argument or config."""
    return load_config().get("runtime", {}).get("fast", False) if fast is None else fast


# --- Model Constructors ---

def make_logistic(random_state: int = 42) -> LogisticRegression:
    """Construct an interpretable baseline regularized logistic regression model."""
    return LogisticRegression(max_iter=500, random_state=random_state)


def make_random_forest(fast: bool | None = None, random_state: int = 42) -> RandomForestClassifier:
    """Construct a bagging ensemble using subsampling to limit tree depth and training latency."""
    cfg = load_model_config().get("random_forest", {})
    params = dict(cfg.get("default", {"n_estimators": 200, "max_samples": 0.2, "min_samples_leaf": 20}))
    if _is_fast(fast):
        params.update(cfg.get("fast", {"n_estimators": 100}))
    return RandomForestClassifier(**params, n_jobs=-1, random_state=random_state)


def lgbm_params(fast: bool | None = None, **overrides) -> dict:
    """Assemble LightGBM hyperparameters with default settings and optional overrides."""
    cfg = load_model_config().get("lgbm", {})
    params = dict(
        cfg.get(
            "default",
            {
                "n_estimators": 300,
                "learning_rate": 0.05,
                "num_leaves": 63,
                "subsample": 0.8,
                "subsample_freq": 1,
                "colsample_bytree": 0.7,
                "min_child_samples": 20,
                "importance_type": "gain",
            },
        )
    )
    if _is_fast(fast):
        params.update(cfg.get("fast", {"n_estimators": 100}))
    params.update(overrides)
    return params


def make_lgbm(fast: bool | None = None, random_state: int = 42, **overrides) -> lgb.LGBMClassifier:
    """Construct a LightGBM classifier with native NaN handling and gradient boosting."""
    return lgb.LGBMClassifier(
        **lgbm_params(fast, **overrides), random_state=random_state, n_jobs=-1, verbose=-1
    )


def build_pipeline(preprocessor, model) -> Pipeline:
    """Bundle preprocessor and estimator into an integrated scikit-learn Pipeline."""
    return Pipeline([("prep", preprocessor), ("model", model)])


def fit_pipeline(preprocessor, model, X: pd.DataFrame, y: pd.Series) -> Pipeline:
    """Fit a combined preprocessing and modeling pipeline on training data."""
    pipeline = build_pipeline(preprocessor, model)
    pipeline.fit(X, y)
    return pipeline


# --- Hyperparameter Tuning ---

def tune_lgbm(
    preprocessor, X: pd.DataFrame, y: pd.Series, fast: bool | None = None
) -> tuple[dict, pd.DataFrame]:
    """Execute chronological cross-validated random search on recent training rows."""
    cfg = load_model_config().get("tuning", {})
    fast = _is_fast(fast)
    budget = cfg.get("fast" if fast else "default", {"n_iter": 3 if fast else 12, "tune_rows": 60000 if fast else 200000})
    space = cfg.get(
        "fast_search_space" if fast else "search_space",
        {"num_leaves": [15, 31], "n_estimators": [100, 200]} if fast else {"num_leaves": [31, 63, 127], "learning_rate": [0.02, 0.05, 0.1]},
    )

    tune_rows = min(budget.get("tune_rows", 200000), len(X))
    X_tune, y_tune = X.iloc[-tune_rows:], y.iloc[-tune_rows:]

    search = RandomizedSearchCV(
        build_pipeline(preprocessor, make_lgbm(fast=fast)),
        param_distributions={f"model__{name}": values for name, values in space.items()},
        n_iter=budget.get("n_iter", 10),
        scoring=cfg.get("scoring", "average_precision"),
        cv=TimeSeriesSplit(n_splits=cfg.get("n_splits", 3)),
        refit=False,
        random_state=load_config().get("project", {}).get("random_state", 42),
        n_jobs=1,
        error_score="raise",
    )
    search.fit(X_tune, y_tune)

    best = {name.replace("model__", ""): value for name, value in search.best_params_.items()}
    trials = pd.DataFrame(search.cv_results_)[["mean_test_score", "std_test_score", "params"]]
    return best, trials.sort_values("mean_test_score", ascending=False).reset_index(drop=True)


# --- Inference and Thresholding ---

def score(pipeline, X: pd.DataFrame) -> np.ndarray:
    """Generate positive-class fraud risk scores in [0, 1]."""
    return pipeline.predict_proba(X)[:, 1]


def flag_top_share(scores, share: float) -> np.ndarray:
    """Return a boolean mask flagging the highest-risk `share` fraction of transactions for review."""
    scores = np.asarray(scores, dtype="float64")
    n_flag = max(1, int(round(len(scores) * share)))
    flagged = np.zeros(len(scores), dtype=bool)
    flagged[np.argsort(-scores)[:n_flag]] = True
    return flagged


# --- Model Registry Management ---

def models_dir() -> Path:
    """Path to the model artifact registry directory."""
    return project_path(load_config()["paths"]["models"])


def save_model(pipeline, name: str, metadata: dict, directory: Path | None = None) -> Path:
    """Persist pipeline artifact (.joblib) and execution metadata (.json)."""
    directory = Path(directory) if directory else models_dir()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.joblib"
    joblib.dump(pipeline, path)
    save_json(metadata, directory / f"{name}.json")
    return path


def load_model(name: str, directory: Path | None = None):
    """Load persisted pipeline and its training/evaluation metadata from registry."""
    directory = Path(directory) if directory else models_dir()
    path = directory / f"{name}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"No saved model called '{name}' in {directory}")
    return joblib.load(path), load_json(directory / f"{name}.json")


def list_models(directory: Path | None = None) -> list[str]:
    """List available model artifacts in the registry."""
    directory = Path(directory) if directory else models_dir()
    return sorted(p.stem for p in directory.glob("*.joblib"))
