"""Dataset loading, merging, schema validation, and chronological splitting."""

import gc
import re
from pathlib import Path

import numpy as np
import pandas as pd

from fraud.config import load_config, project_path

SECONDS_PER_DAY = 86_400
TRANSACTION_FILE = "train_transaction.csv"
IDENTITY_FILE = "train_identity.csv"

# Regex patterns matching domain feature groups from the IEEE-CIS competition description.
COLUMN_PATTERNS = {
    "target": r"^isFraud$",
    "identifier": r"^TransactionID$",
    "time": r"^TransactionDT$",
    "amount": r"^TransactionAmt$",
    "product": r"^ProductCD$",
    "card": r"^card\d$",
    "address_distance": r"^(addr\d|dist\d)$",
    "email": r"^[PR]_emaildomain$",
    "C_counts": r"^C\d+$",
    "D_timedeltas": r"^D\d+$",
    "M_match_flags": r"^M\d+$",
    "V_vesta": r"^V\d+$",
    "identity_id": r"^id_\d+$",
    "device": r"^Device(Type|Info)$",
}


def downcast(df: pd.DataFrame) -> pd.DataFrame:
    """Downcast numeric columns to reduce in-memory footprint without loss of precision."""
    for col in df.select_dtypes("float64").columns:
        df[col] = df[col].astype("float32")
    for col in df.select_dtypes("int64").columns:
        df[col] = pd.to_numeric(df[col], downcast="integer")
    return df


def load_csv(path: Path, chunksize: int = 100_000) -> pd.DataFrame:
    """Read a large CSV in chunks with per-chunk downcasting to avoid RAM spikes."""
    chunks = [downcast(chunk) for chunk in pd.read_csv(path, chunksize=chunksize)]
    return pd.concat(chunks, ignore_index=True)


def raw_dir() -> Path:
    """Path to raw dataset directory from project config."""
    return project_path(load_config()["paths"]["raw"])


def load_raw(directory: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load raw transaction and identity CSV tables."""
    directory = Path(directory) if directory else raw_dir()
    for name in (TRANSACTION_FILE, IDENTITY_FILE):
        if not (directory / name).exists():
            raise FileNotFoundError(f"{name} not found in {directory}. Please place Kaggle files there.")
    return load_csv(directory / TRANSACTION_FILE), load_csv(directory / IDENTITY_FILE)


def text_columns(df: pd.DataFrame) -> list[str]:
    """Identify object/string columns for categorical encoding."""
    return [
        col
        for col in df.columns
        if not isinstance(df[col].dtype, pd.CategoricalDtype)
        and (pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]))
    ]


def merge_tables(trans: pd.DataFrame, ident: pd.DataFrame) -> pd.DataFrame:
    """Left-join transactions with identity records and sort chronologically by TransactionDT."""
    df = trans.merge(ident, on="TransactionID", how="left")
    # Enforce strictly chronological sorting so downstream time splits are leak-free
    df = df.sort_values("TransactionDT", kind="stable").reset_index(drop=True)
    for col in text_columns(df):
        df[col] = df[col].astype("category")
    return df


def interim_path(interim_dir: Path | None = None) -> Path:
    """Path to the cached merged parquet file."""
    directory = (
        Path(interim_dir) if interim_dir else project_path(load_config()["paths"]["interim"])
    )
    return directory / "merged.parquet"


def build_interim(
    force: bool = False, raw_dir: Path | None = None, interim_dir: Path | None = None
) -> pd.DataFrame:
    """Load merged dataset from parquet cache, or build and cache from raw CSVs on first run."""
    out = interim_path(interim_dir)
    if out.exists() and not force:
        return pd.read_parquet(out)

    trans, ident = load_raw(raw_dir)
    df = merge_tables(trans, ident)
    del trans, ident
    gc.collect()

    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out)
    return df


def assign_group(column: str) -> str:
    """Map a column name to its functional IEEE-CIS feature group."""
    for group, pattern in COLUMN_PATTERNS.items():
        if re.match(pattern, column):
            return group
    return "UNASSIGNED"


def column_audit(df: pd.DataFrame) -> pd.DataFrame:
    """Generate a summary table documenting data types, missingness, and cardinality per column."""
    return pd.DataFrame(
        {
            "group": [assign_group(c) for c in df.columns],
            "dtype": df.dtypes.astype(str).to_numpy(),
            "missing_pct": (df.isna().mean() * 100).round(1).to_numpy(),
            "n_unique": df.nunique().to_numpy(),
        },
        index=df.columns,
    )


def validate_merged(df: pd.DataFrame) -> dict:
    """Run baseline sanity assertions on keys, binary labels, positive amounts, and time order."""
    assert df["TransactionID"].is_unique, "Duplicate TransactionIDs found"
    assert set(df["isFraud"].unique()) <= {0, 1}, "Target has values other than 0/1"
    assert df["TransactionAmt"].min() > 0, "Non-positive transaction amounts found"
    assert df["TransactionDT"].is_monotonic_increasing, "Rows are not in chronological order"

    return {
        "rows": len(df),
        "columns": df.shape[1],
        "fraud_rate_pct": float(round(df["isFraud"].mean() * 100, 3)),
        "identity_coverage_pct": float(round(df["id_01"].notna().mean() * 100, 1)),
        "columns_over_50pct_missing": int((df.isna().mean() > 0.5).sum()),
        "memory_gb": float(round(df.memory_usage(deep=True).sum() / 1e9, 2)),
    }


def time_split(
    df: pd.DataFrame,
    time_col: str = "TransactionDT",
    train_frac: float = 0.70,
    valid_frac: float = 0.15,
) -> pd.Series:
    """Assign train/valid/test partition labels based strictly on timestamp quantiles."""
    cut_train, cut_valid = df[time_col].quantile([train_frac, train_frac + valid_frac])
    return pd.cut(
        df[time_col],
        bins=[-np.inf, cut_train, cut_valid, np.inf],
        labels=["train", "valid", "test"],
    )


def make_splits(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Partition a dataframe into train/valid/test splits using configured time proportions."""
    cfg = load_config()
    time_col = cfg.get("project", {}).get("time_col", "TransactionDT")
    train_frac = cfg.get("split", {}).get("train_frac", 0.70)
    valid_frac = cfg.get("split", {}).get("valid_frac", 0.15)
    labels = time_split(df, time_col=time_col, train_frac=train_frac, valid_frac=valid_frac)
    return {name: df[labels == name] for name in ("train", "valid", "test")}


def describe_splits(splits: dict[str, pd.DataFrame], target: str = "isFraud") -> pd.DataFrame:
    """Summarize row counts, fraud cases, fraud rate, and day span across partitions."""
    rows = []
    for name, part in splits.items():
        days = part["TransactionDT"] // SECONDS_PER_DAY
        rows.append(
            {
                "part": name,
                "rows": len(part),
                "fraud_cases": int(part[target].sum()),
                "fraud_rate_%": round(part[target].mean() * 100, 2),
                "first_day": int(days.min()),
                "last_day": int(days.max()),
            }
        )
    return pd.DataFrame(rows).set_index("part")
