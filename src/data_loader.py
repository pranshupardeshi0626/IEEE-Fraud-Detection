"""Data loader module for IEEE fraud detection with memory optimization."""

from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import pandas as pd
import streamlit as st


def reduce_mem_usage(df: pd.DataFrame, verbose: bool = False) -> pd.DataFrame:
    """Downcast numeric types to reduce DataFrame memory footprint."""
    start_mem = df.memory_usage().sum() / 1024**2
    for col in df.columns:
        col_type = df[col].dtype
        if col_type != object and not pd.api.types.is_categorical_dtype(col_type):
            c_min = df[col].min()
            c_max = df[col].max()
            if str(col_type)[:3] == "int":
                if c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
            elif str(col_type)[:5] == "float":
                if c_min > np.finfo(np.float32).min and c_max < np.finfo(np.float32).max:
                    df[col] = df[col].astype(np.float32)

    end_mem = df.memory_usage().sum() / 1024**2
    if verbose:
        print(f"Memory reduced from {start_mem:.2f}MB to {end_mem:.2f}MB")
    return df


def generate_synthetic_data(n_samples: int = 1500, random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generate synthetic IEEE-CIS transaction and identity tables for fallback demo."""
    rng = np.random.default_rng(random_state)
    tx_ids = np.arange(3000000, 3000000 + n_samples, dtype=np.int32)
    fraud_flags = rng.choice([0, 1], size=n_samples, p=[0.965, 0.035])

    product_codes = rng.choice(["W", "C", "R", "H", "S"], size=n_samples, p=[0.74, 0.12, 0.07, 0.04, 0.03])
    amounts = np.where(
        fraud_flags == 1,
        np.exp(rng.normal(5.0, 1.2, size=n_samples)),
        np.exp(rng.normal(4.2, 0.9, size=n_samples))
    ).round(2)
    amounts = np.clip(amounts, 1.0, 5000.0)

    times = np.sort(rng.integers(86400, 86400 * 90, size=n_samples))

    card4_vals = rng.choice(["visa", "mastercard", "discover", "american express"], size=n_samples, p=[0.65, 0.32, 0.02, 0.01])
    card6_vals = rng.choice(["debit", "credit"], size=n_samples, p=[0.75, 0.25])
    emails = rng.choice(
        ["gmail.com", "yahoo.com", "hotmail.com", "anonymous.com", "outlook.com", None],
        size=n_samples,
        p=[0.40, 0.20, 0.15, 0.10, 0.05, 0.10]
    )

    addr1_vals = rng.choice([299.0, 325.0, 494.0, 126.0, None], size=n_samples, p=[0.3, 0.25, 0.15, 0.15, 0.15])

    tx_df = pd.DataFrame({
        "TransactionID": tx_ids,
        "isFraud": fraud_flags,
        "TransactionDT": times,
        "TransactionAmt": amounts,
        "ProductCD": product_codes,
        "card1": rng.integers(1000, 18000, size=n_samples),
        "card2": rng.choice([111.0, 321.0, 555.0, 490.0, None], size=n_samples),
        "card3": rng.choice([150.0, 185.0, None], size=n_samples, p=[0.85, 0.10, 0.05]),
        "card4": card4_vals,
        "card5": rng.choice([226.0, 166.0, 102.0, None], size=n_samples),
        "card6": card6_vals,
        "addr1": addr1_vals,
        "addr2": rng.choice([87.0, None], size=n_samples, p=[0.9, 0.1]),
        "dist1": rng.choice([1.0, 10.0, 25.0, None], size=n_samples, p=[0.2, 0.2, 0.1, 0.5]),
        "P_emaildomain": emails,
        "R_emaildomain": rng.choice(["gmail.com", "yahoo.com", None], size=n_samples, p=[0.15, 0.1, 0.75]),
        "C1": rng.integers(1, 15, size=n_samples),
        "C2": rng.integers(1, 10, size=n_samples),
        "D1": rng.choice([0.0, 14.0, 30.0, None], size=n_samples),
        "D2": rng.choice([10.0, 60.0, None], size=n_samples),
        "V7": rng.choice([1.0, 2.0, None], size=n_samples),
        "V26": rng.choice([1.0, 0.0, None], size=n_samples),
        "V30": rng.choice([0.0, 1.0, None], size=n_samples),
        "V35": rng.choice([1.0, None], size=n_samples),
        "V43": rng.choice([0.0, 1.0, None], size=n_samples),
    })

    # Identity table: only ~25-30% of transactions have identity records
    has_id = rng.choice([True, False], size=n_samples, p=[0.28, 0.72])
    id_sub_ids = tx_ids[has_id]
    n_id = len(id_sub_ids)

    id_df = pd.DataFrame({
        "TransactionID": id_sub_ids,
        "id_01": rng.choice([-5.0, -20.0, -100.0, 0.0], size=n_id),
        "id_02": rng.integers(10000, 400000, size=n_id),
        "DeviceType": rng.choice(["desktop", "mobile"], size=n_id, p=[0.55, 0.45]),
        "DeviceInfo": rng.choice(["Windows", "iOS Device", "MacOS", "SM-G960F", "Trident/7.0"], size=n_id),
    })

    return tx_df, id_df


@st.cache_data(show_spinner="Loading and preparing fraud transaction records...")
def load_merged_data(max_rows: Optional[int] = 50000) -> pd.DataFrame:
    """Load transaction and identity tables, downcast types, and left-join on TransactionID."""
    candidate_paths = [
        (Path("data/raw/train_transaction.csv"), Path("data/raw/train_identity.csv")),
        (Path("../data/raw/train_transaction.csv"), Path("../data/raw/train_identity.csv")),
        (Path(__file__).resolve().parent.parent / "data/raw/train_transaction.csv",
         Path(__file__).resolve().parent.parent / "data/raw/train_identity.csv")
    ]

    tx_path, id_path = None, None
    for p_tx, p_id in candidate_paths:
        if p_tx.exists() and p_id.exists():
            tx_path, id_path = p_tx, p_id
            break

    if tx_path and id_path:
        try:
            tx = pd.read_csv(tx_path, nrows=max_rows)
            ident = pd.read_csv(id_path, nrows=max_rows)
            tx = reduce_mem_usage(tx)
            ident = reduce_mem_usage(ident)
            merged = tx.merge(ident, on="TransactionID", how="left")
            return reduce_mem_usage(merged)
        except Exception as e:
            st.warning(f"Could not parse local CSVs ({e}). Using synthetic demonstration data.")

    # Fallback to realistic synthetic data
    tx_syn, id_syn = generate_synthetic_data(n_samples=max_rows or 2500)
    merged = tx_syn.merge(id_syn, on="TransactionID", how="left")
    return reduce_mem_usage(merged)
