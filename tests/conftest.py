"""Shared pytest fixtures and synthetic IEEE-CIS transaction generation."""

import sys
from pathlib import Path

# Add src to sys.path so tests can import fraud modules directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import pandas as pd
import pytest

from fraud.data.dataset import merge_tables

DEVICES = [
    "SM-G960F Build/R16NW",
    "iOS Device",
    "Windows",
    "hi6210sft Build/MRA58K",
    "LG-H870 Build/NRD90U",
    "Moto G (5) Build",
]
EMAILS = [
    "gmail.com",
    "yahoo.com",
    "hotmail.com",
    "outlook.com",
    "anonymous.com",
    "aol.com",
    "icloud.com",
]
V_GROUP_BLANK_RATES = [
    0.75, 0.0, 0.0, 0.74, 0.84, 0.15, 0.15, 0.16, 0.74, 0.30, 0.84, 0.74, 0.55, 0.0
]


def make_transactions(
    n: int = 4000, seed: int = 7, n_v: int = 339
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate realistic synthetic IEEE-CIS transaction and identity tables for testing."""
    rng = np.random.default_rng(seed)
    dt = np.sort(rng.integers(86_400, 86_400 * 183, n))
    tid = np.arange(2_987_000, 2_987_000 + n)

    product = rng.choice(["W", "C", "R", "H", "S"], n, p=[0.6, 0.1, 0.1, 0.12, 0.08])
    card6 = rng.choice(["debit", "credit"], n, p=[0.75, 0.25])
    amount = np.round(np.exp(rng.normal(4.4, 1.2, n)), 2)
    whole = rng.random(n) < 0.1
    amount[whole] = np.round(amount[whole], 0)
    has_identity = rng.random(n) < 0.25
    p_email = rng.choice(EMAILS, n)
    r_email = np.where(product == "W", None, rng.choice(EMAILS, n)).astype(object)
    hour = (dt // 3600) % 24

    logit = (
        -4.0
        + 1.6 * (product == "C")
        + 0.9 * (card6 == "credit")
        + 1.1 * has_identity
        + 0.5 * (r_email == "gmail.com")
        + 0.4 * ((hour >= 2) & (hour <= 6))
    )
    fraud = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

    trans = pd.DataFrame(
        {
            "TransactionID": tid,
            "isFraud": fraud,
            "TransactionDT": dt,
            "TransactionAmt": amount,
            "ProductCD": product,
            "card1": rng.integers(1000, 1000 + max(50, n // 8), n),
            "card2": np.where(rng.random(n) < 0.015, np.nan, rng.integers(100, 600, n)),
            "card3": rng.choice([150.0, 185.0, 144.0], n),
            "card4": rng.choice(
                ["visa", "mastercard", "american express", "discover"],
                n,
                p=[0.65, 0.28, 0.04, 0.03],
            ),
            "card5": rng.choice([226.0, 224.0, 166.0, 102.0], n),
            "card6": card6,
            "addr1": np.where(rng.random(n) < 0.115, np.nan, rng.integers(100, 540, n)),
            "addr2": np.where(rng.random(n) < 0.115, np.nan, 87.0),
            "dist1": np.where(rng.random(n) < 0.6, np.nan, rng.exponential(100, n)),
            "dist2": np.where(rng.random(n) < 0.93, np.nan, rng.exponential(200, n)),
            "P_emaildomain": p_email,
            "R_emaildomain": r_email,
        }
    )
    for i in range(1, 15):
        trans[f"C{i}"] = rng.poisson(2 + fraud * 1.5, n).astype(float)
    for i in range(1, 16):
        trans[f"D{i}"] = np.where(rng.random(n) < 0.5, np.nan, rng.exponential(30, n))
    for i in range(1, 10):
        trans[f"M{i}"] = rng.choice(["T", "F", None], n, p=[0.4, 0.2, 0.4])

    sizes = np.full(len(V_GROUP_BLANK_RATES), n_v // len(V_GROUP_BLANK_RATES))
    sizes[: n_v - sizes.sum()] += 1
    v_index = 1
    v_blocks = {}
    for rate, size in zip(V_GROUP_BLANK_RATES, sizes):
        blank = rng.random(n) < rate
        base = rng.normal(0, 1, n) + 0.4 * fraud
        for _ in range(int(size)):
            column = base * rng.uniform(0.5, 1.5) + rng.normal(0, 0.8, n)
            column[blank] = np.nan
            v_blocks[f"V{v_index}"] = column
            v_index += 1
    trans = pd.concat([trans, pd.DataFrame(v_blocks)], axis=1)
    if "V107" in trans.columns:
        trans["V107"] = 1.0

    ident = pd.DataFrame({"TransactionID": tid[has_identity]})
    n_id = int(has_identity.sum())
    for i in range(1, 12):
        ident[f"id_{i:02d}"] = rng.normal(0, 10, n_id)
    for i in range(12, 39):
        ident[f"id_{i:02d}"] = rng.choice(["Found", "NotFound", "New"], n_id)
    ident["DeviceType"] = rng.choice(["mobile", "desktop"], n_id)
    ident["DeviceInfo"] = rng.choice(DEVICES, n_id)
    return trans, ident


def write_csvs(directory, n: int = 4000, seed: int = 7, n_v: int = 339) -> Path:
    """Write train_transaction.csv and train_identity.csv into target directory."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    trans, ident = make_transactions(n, seed, n_v)
    trans.to_csv(directory / "train_transaction.csv", index=False)
    ident.to_csv(directory / "train_identity.csv", index=False)
    return directory


@pytest.fixture(scope="session")
def raw_tables():
    return make_transactions(n=4000, seed=7, n_v=60)


@pytest.fixture(scope="session")
def merged(raw_tables):
    trans, ident = raw_tables
    return merge_tables(trans, ident)
