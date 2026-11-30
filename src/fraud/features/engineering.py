"""Domain feature engineering: amount transforms, temporal cycles, email/device mappings, entity history, and missingness."""

import hashlib

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from fraud.config import load_features_config

TIME_COLUMNS = ["hour_of_day", "day_of_week"]
AMOUNT_COLUMNS = ["log_amount", "amt_is_whole", "amt_cents"]
EMAIL_DEVICE_NUMERIC = ["email_match", "provider_match", "r_email_missing", "device_is_mobile"]
EMAIL_DEVICE_CATEGORICAL = ["p_provider", "r_provider", "device_family"]
ENTITY_COLUMNS = ["prior_count", "seconds_since_prev", "prior_mean_amount", "amount_vs_prior_mean"]

D_COLS = [f"D{i}" for i in range(1, 16)]
M_COLS = [f"M{i}" for i in range(1, 10)]
ID_NUM_COLS = [f"id_{i:02d}" for i in range(1, 12)]
MISSINGNESS_COLUMNS = [
    "has_identity",
    "addr1_missing",
    "dist1_missing",
    "d_missing_count",
    "m_missing_count",
    "id_missing_count",
]


# --- Amount Features ---

def make_amount_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract price magnitude and cent fractional patterns."""
    amount = df["TransactionAmt"].astype("float64")
    return pd.DataFrame(
        {
            "log_amount": np.log1p(amount),
            "amt_is_whole": (amount % 1 == 0).astype(int),
            "amt_cents": ((amount % 1) * 100).round().astype(int),
        },
        index=df.index,
    )


# --- Temporal Features ---

def make_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute cyclical hour of day and day of week from TransactionDT seconds."""
    seconds = df["TransactionDT"].astype("int64")
    return pd.DataFrame(
        {
            "hour_of_day": (seconds // 3600) % 24,
            "day_of_week": (seconds // 86_400) % 7,
        },
        index=df.index,
    )


# --- Email & Device Features ---

def provider_group(domains: pd.Series, mapping: dict[str, list[str]]) -> pd.Series:
    """Group email domains into provider clusters (google, microsoft, yahoo, etc.)."""
    text = domains.astype("object").str.lower()
    result = pd.Series("other", index=domains.index, dtype="object")
    for group, patterns in mapping.items():
        matched = pd.Series(False, index=domains.index)
        for pattern in patterns:
            if pattern.endswith("*"):
                matched |= text.str.startswith(pattern[:-1], na=False)
            else:
                matched |= text == pattern
        result[matched] = group
    result[text.isna()] = "missing"
    return result


def device_family(info: pd.Series, rules: list[dict]) -> pd.Series:
    """Parse device brand/family from the DeviceInfo user-agent string."""
    text = info.astype("object").str.lower()
    result = pd.Series("other", index=info.index, dtype="object")
    assigned = pd.Series(False, index=info.index)
    for rule in rules:
        matched = pd.Series(False, index=info.index)
        for start in rule.get("startswith", []):
            matched |= text.str.startswith(start, na=False)
        for part in rule.get("contains", []):
            matched |= text.str.contains(part, na=False, regex=False)
        matched &= ~assigned
        result[matched] = rule["family"]
        assigned |= matched
    result[text.isna()] = "missing"
    return result


def make_email_device_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build domain matching, provider grouping, and mobile device flags."""
    cfg = load_features_config()
    purchaser = df["P_emaildomain"].astype("object")
    recipient = df["R_emaildomain"].astype("object")

    p_provider = provider_group(df["P_emaildomain"], cfg.get("provider_groups", {}))
    r_provider = provider_group(df["R_emaildomain"], cfg.get("provider_groups", {}))
    both_present = purchaser.notna() & recipient.notna()

    return pd.DataFrame(
        {
            "email_match": ((purchaser == recipient) & both_present).astype(int),
            "provider_match": (
                (p_provider == r_provider) & ~p_provider.isin(["missing", "other"])
            ).astype(int),
            "r_email_missing": recipient.isna().astype(int),
            "device_is_mobile": df["DeviceType"]
            .astype("object")
            .map({"mobile": 1.0, "desktop": 0.0}),
            "p_provider": p_provider,
            "r_provider": r_provider,
            "device_family": device_family(df["DeviceInfo"], cfg.get("device_rules", [])),
        },
        index=df.index,
    ).astype({"device_is_mobile": "float64"})


# --- Entity History Features ---

def make_entity_features(df: pd.DataFrame, key_columns: list[str] | None = None) -> pd.DataFrame:
    """Calculate causal past transaction velocity and amount ratios per card profile."""
    key_columns = key_columns or load_features_config().get(
        "entity_key", ["card1", "card2", "card3", "card5", "addr1"]
    )
    work = df[[*key_columns, "TransactionDT", "TransactionAmt"]].copy()
    work = work.sort_values("TransactionDT", kind="stable")

    work["profile"] = work.groupby(key_columns, dropna=False, observed=True).ngroup()
    grouped = work.groupby("profile")

    amount = work["TransactionAmt"].astype("float64")
    prior_count = grouped.cumcount()
    seconds_since_prev = work["TransactionDT"] - grouped["TransactionDT"].shift(1)

    earlier_total = amount.groupby(work["profile"]).cumsum() - amount
    prior_mean = (earlier_total / prior_count.replace(0, np.nan)).astype("float64")

    out = pd.DataFrame(
        {
            "prior_count": prior_count,
            "seconds_since_prev": seconds_since_prev.astype("float64"),
            "prior_mean_amount": prior_mean,
            "amount_vs_prior_mean": amount / prior_mean,
        },
        index=work.index,
    )
    return out.reindex(df.index)


# --- Missingness & V-Features Dimensionality Reduction ---

def _count_blank(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    present = [c for c in columns if c in df.columns]
    if not present:
        return pd.Series(0, index=df.index)
    return df[present].isna().sum(axis=1)


def make_missingness_features(df: pd.DataFrame) -> pd.DataFrame:
    """Construct structural missingness indicators across identity, address, and masked blocks."""
    return pd.DataFrame(
        {
            "has_identity": df["id_01"].notna().astype(int),
            "addr1_missing": df["addr1"].isna().astype(int),
            "dist1_missing": df["dist1"].isna().astype(int),
            "d_missing_count": _count_blank(df, D_COLS),
            "m_missing_count": _count_blank(df, M_COLS),
            "id_missing_count": _count_blank(df, ID_NUM_COLS),
        },
        index=df.index,
    )


def v_columns(df: pd.DataFrame) -> list[str]:
    """Retrieve all anonymous Vesta V column names."""
    return [c for c in df.columns if c.startswith("V") and c[1:].isdigit()]


def blank_pattern_groups(
    df: pd.DataFrame, columns: list[str] | None = None
) -> dict[str, list[str]]:
    """Cluster V-columns by identical missingness masks to find availability groups."""
    columns = columns or v_columns(df)
    blank = df[columns].isna()
    groups: dict[str, list[str]] = {}
    for col in columns:
        fingerprint = hashlib.md5(blank[col].to_numpy().tobytes()).hexdigest()
        groups.setdefault(fingerprint, []).append(col)
    return groups


def select_representatives(
    df: pd.DataFrame,
    groups: dict[str, list[str]],
    target: str = "isFraud",
    per_group: int = 1,
    sample_rows: int = 100_000,
    seed: int = 42,
) -> list[str]:
    """Select the single strongest V-column per availability group using training-only AUC."""
    data = df.sample(min(sample_rows, len(df)), random_state=seed)
    selected = []
    for columns in groups.values():
        scored = []
        for col in columns:
            present = data[col].notna()
            y = data.loc[present, target]
            if present.sum() < 1000 or y.nunique() < 2 or data.loc[present, col].nunique() < 2:
                continue
            auc = roc_auc_score(y, data.loc[present, col].astype("float64"))
            scored.append((abs(auc - 0.5), col))
        scored.sort(reverse=True)
        selected.extend(col for _, col in scored[:per_group])
    return sorted(selected, key=lambda name: int(name[1:]))


def constant_columns(df: pd.DataFrame, columns: list[str]) -> list[str]:
    """Identify columns with at most 1 distinct non-null value."""
    counts = df[columns].nunique()
    return list(counts[counts <= 1].index)


def correlation_drop_candidates(
    df: pd.DataFrame,
    groups: dict[str, list[str]],
    threshold: float = 0.95,
    sample_rows: int = 100_000,
) -> list[str]:
    """Identify collinear columns with pairwise Pearson correlation >= threshold."""
    data = df.sample(min(sample_rows, len(df)), random_state=42)
    to_drop = []
    for columns in groups.values():
        corr = data[columns].astype("float32").corr().abs()
        kept: list[str] = []
        for col in columns:
            if any(corr.loc[col, k] >= threshold for k in kept if not np.isnan(corr.loc[col, k])):
                to_drop.append(col)
            else:
                kept.append(col)
    return to_drop
