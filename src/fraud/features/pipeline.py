"""Preprocessing and encoding pipelines separating stateless feature computation from stateful training transforms."""

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

from fraud.features.engineering import (
    AMOUNT_COLUMNS,
    D_COLS,
    EMAIL_DEVICE_CATEGORICAL,
    EMAIL_DEVICE_NUMERIC,
    ENTITY_COLUMNS,
    ID_NUM_COLS,
    M_COLS,
    MISSINGNESS_COLUMNS,
    TIME_COLUMNS,
    make_amount_features,
    make_email_device_features,
    make_entity_features,
    make_missingness_features,
    make_time_features,
)
from fraud.utils import load_json, save_json

C_COLS = [f"C{i}" for i in range(1, 15)]
CODE_COLS = ["card1", "card2", "card3", "card5", "addr1", "addr2"]
PASSTHROUGH = ["TransactionID", "isFraud", "TransactionDT"]


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Replace categorical values with their frequency proportion in training data."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.columns_ = list(X.columns)
        self.shares_ = {col: X[col].value_counts() / len(X) for col in self.columns_}
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        out = pd.DataFrame(index=X.index)
        for col in self.columns_:
            out[col] = X[col].map(self.shares_[col]).fillna(0.0).astype(float)
        return out

    def get_feature_names_out(self, input_features=None):
        return np.array(self.columns_)


def log_clip(values):
    """Log-transform right-skewed count values: log(1 + max(x, 0))."""
    return np.log1p(np.clip(values, 0, None))


@dataclass
class FeatureSpec:
    """Feature contract specifying raw, engineered, and categorical feature families."""

    numeric: list[str]
    codes: list[str]
    categorical: list[str]
    groups: dict[str, dict[str, list[str]]]
    active: list[str] = field(default_factory=list)

    @classmethod
    def build(cls, v_selected: list[str]) -> "FeatureSpec":
        numeric = ["TransactionAmt", "dist1", "dist2", *C_COLS, *D_COLS, *ID_NUM_COLS, *v_selected]
        categorical = [
            "ProductCD",
            "card4",
            "card6",
            "DeviceType",
            "P_emaildomain",
            "R_emaildomain",
            *M_COLS,
        ]
        groups = {
            "amount": {"numeric": AMOUNT_COLUMNS},
            "time": {"numeric": TIME_COLUMNS},
            "missingness": {"numeric": MISSINGNESS_COLUMNS},
            "email_device": {
                "numeric": EMAIL_DEVICE_NUMERIC,
                "categorical": EMAIL_DEVICE_CATEGORICAL,
                "frequency": ["DeviceInfo"],
            },
            "entity": {"numeric": ENTITY_COLUMNS, "frequency": ["card1", "card2", "addr1"]},
        }
        return cls(numeric, CODE_COLS, categorical, groups, active=list(groups))

    def without(self, *names: str) -> "FeatureSpec":
        """Generate an ablated feature specification with specified feature groups removed."""
        unknown = set(names) - set(self.groups)
        if unknown:
            raise ValueError(f"Unknown feature groups: {sorted(unknown)}")
        return replace(self, active=[g for g in self.active if g not in names])

    def base_only(self) -> "FeatureSpec":
        """Generate a feature specification containing only raw columns without engineered features."""
        return replace(self, active=[])

    def _from_groups(self, kind: str) -> list[str]:
        return [c for g in self.active for c in self.groups[g].get(kind, [])]

    @property
    def engineered_numeric(self) -> list[str]:
        return self._from_groups("numeric")

    @property
    def all_categorical(self) -> list[str]:
        return self.categorical + self._from_groups("categorical")

    @property
    def frequency(self) -> list[str]:
        return self._from_groups("frequency")

    def raw_columns(self) -> list[str]:
        """List of raw source columns required in the input table."""
        return list(dict.fromkeys(self.numeric + self.codes + self.categorical + ["DeviceInfo"]))


def save_v_selected(columns: list[str], path) -> None:
    """Save selected representative V columns to JSON."""
    save_json({"v_selected": columns}, path)


def load_v_selected(path) -> list[str]:
    """Load selected representative V columns from JSON."""
    return load_json(path)["v_selected"]


def build_feature_frame(df: pd.DataFrame, spec: FeatureSpec) -> pd.DataFrame:
    """Construct full feature dataset combining base features with engineered groups."""
    keep = list(dict.fromkeys([c for c in PASSTHROUGH if c in df.columns] + spec.raw_columns()))
    base = df[keep]

    engineered = [
        make_amount_features(df),
        make_time_features(df),
        make_missingness_features(df),
        make_email_device_features(df),
        make_entity_features(df),
    ]
    out = pd.concat([base, *engineered], axis=1)

    for col in out.columns:
        if isinstance(out[col].dtype, pd.CategoricalDtype):
            out[col] = out[col].astype("object")
    return out


def split_xy(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate model inputs from target and metadata columns."""
    return frame.drop(columns=["isFraud", "TransactionID"], errors="ignore"), frame["isFraud"]


def make_tree_preprocessor(spec: FeatureSpec) -> ColumnTransformer:
    """Build GBDT preprocessor preserving NaNs and ordinal encoding categoricals."""
    steps = [
        ("num", "passthrough", spec.numeric + spec.codes + spec.engineered_numeric),
        (
            "cat",
            OrdinalEncoder(
                handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-2
            ),
            spec.all_categorical,
        ),
    ]
    if spec.frequency:
        steps.append(("freq", FrequencyEncoder(), spec.frequency))
    return ColumnTransformer(steps).set_output(transform="pandas")


def make_linear_preprocessor(spec: FeatureSpec) -> ColumnTransformer:
    """Build linear model preprocessor with median imputation, missingness indicators, and scaling."""
    plain_numeric = [c for c in spec.numeric if c not in C_COLS] + spec.engineered_numeric
    steps = [
        (
            "counts",
            Pipeline(
                [
                    ("log", FunctionTransformer(log_clip, feature_names_out="one-to-one")),
                    ("scale", StandardScaler()),
                ]
            ),
            C_COLS,
        ),
        (
            "num",
            Pipeline(
                [
                    ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                    ("scale", StandardScaler()),
                ]
            ),
            plain_numeric,
        ),
        (
            "cat",
            OneHotEncoder(
                handle_unknown="infrequent_if_exist", min_frequency=500, sparse_output=False
            ),
            spec.all_categorical,
        ),
    ]
    if spec.frequency:
        steps.append(
            (
                "freq",
                Pipeline([("freq", FrequencyEncoder()), ("scale", StandardScaler())]),
                spec.frequency,
            )
        )
    return ColumnTransformer(steps).set_output(transform="pandas")
