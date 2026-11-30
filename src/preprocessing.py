"""Preprocessing and feature transformation pipeline for IEEE-CIS fraud scoring."""

from typing import List, Optional
import numpy as np
import pandas as pd

# Canonical feature sets expected by the trained LightGBM ColumnTransformer
CAT_COLUMNS = [
    "ProductCD", "card4", "card6", "DeviceType", "P_emaildomain", "R_emaildomain",
    "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9",
    "p_provider", "r_provider", "device_family"
]

FREQ_COLUMNS = ["DeviceInfo", "card1", "card2", "addr1"]


def extract_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract cyclical hour and calendar day features from raw TransactionDT seconds."""
    df = df.copy()
    if "TransactionDT" in df.columns:
        dt = pd.to_numeric(df["TransactionDT"], errors="coerce").fillna(0).astype(float)
        hour = (dt // 3600) % 24
        day = (dt // 86400) % 7
        df["hour_of_day"] = hour
        df["day_of_week"] = day
        df["sin_hour"] = np.sin(2 * np.pi * hour / 24.0)
        df["cos_hour"] = np.cos(2 * np.pi * hour / 24.0)
    else:
        df["hour_of_day"] = 12.0
        df["day_of_week"] = 3.0
        df["sin_hour"] = 0.0
        df["cos_hour"] = 1.0
    return df


def extract_amount_features(df: pd.DataFrame) -> pd.DataFrame:
    """Log-transform transaction amounts and capture integer pricing anomalies."""
    df = df.copy()
    if "TransactionAmt" in df.columns:
        amt = pd.to_numeric(df["TransactionAmt"], errors="coerce").fillna(0.0)
        df["log_amount"] = np.log1p(np.maximum(amt, 0.0))
        df["amt_is_whole"] = (amt % 1.0 == 0.0).astype(int)
        df["amt_cents"] = (amt - np.floor(amt)).round(2)
    else:
        df["log_amount"] = 0.0
        df["amt_is_whole"] = 1
        df["amt_cents"] = 0.0
    return df


def extract_missingness_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive informative missingness indicators from key identity and address fields."""
    df = df.copy()
    df["has_identity"] = (
        df["DeviceType"].notna().astype(int)
        if "DeviceType" in df.columns
        else 0
    )
    df["addr1_missing"] = (
        df["addr1"].isna().astype(int)
        if "addr1" in df.columns
        else 1
    )
    df["dist1_missing"] = (
        df["dist1"].isna().astype(int)
        if "dist1" in df.columns
        else 1
    )
    df["r_email_missing"] = (
        df["R_emaildomain"].isna().astype(int)
        if "R_emaildomain" in df.columns
        else 1
    )

    # Count missing values across common prefix groups
    d_cols = [c for c in df.columns if c.startswith("D") and c[1:].isdigit()]
    df["d_missing_count"] = df[d_cols].isna().sum(axis=1) if d_cols else 0

    m_cols = [c for c in df.columns if c.startswith("M") and c[1:].isdigit()]
    df["m_missing_count"] = df[m_cols].isna().sum(axis=1) if m_cols else 0

    id_cols = [c for c in df.columns if c.startswith("id_")]
    df["id_missing_count"] = df[id_cols].isna().sum(axis=1) if id_cols else 0
    return df


def extract_email_and_device_features(df: pd.DataFrame) -> pd.DataFrame:
    """Parse top-level domains and standardize device classifications."""
    df = df.copy()
    if "P_emaildomain" in df.columns:
        p_str = df["P_emaildomain"].astype(str).str.split(".").str[0]
        df["p_provider"] = p_str.replace(["nan", "None", "<NA>", ""], "missing")
    else:
        df["p_provider"] = "missing"

    if "R_emaildomain" in df.columns:
        r_str = df["R_emaildomain"].astype(str).str.split(".").str[0]
        df["r_provider"] = r_str.replace(["nan", "None", "<NA>", ""], "missing")
    else:
        df["r_provider"] = "missing"

    df["email_match"] = (
        (df["p_provider"] == df["r_provider"]) & (df["p_provider"] != "missing")
    ).astype(int)
    df["provider_match"] = df["email_match"]

    if "DeviceType" in df.columns:
        df["device_is_mobile"] = (df["DeviceType"].astype(str).str.lower() == "mobile").astype(int)
    else:
        df["device_is_mobile"] = 0

    if "DeviceInfo" in df.columns:
        info = df["DeviceInfo"].astype(str).str.lower()
        family = np.where(
            info.str.contains("windows|trident"),
            "windows",
            np.where(
                info.str.contains("ios|iphone|ipad"),
                "ios",
                np.where(
                    info.str.contains("sm-|moto|lg|huawei|android"),
                    "android",
                    np.where(info.str.contains("mac"), "macos", "other")
                )
            )
        )
        df["device_family"] = family
    else:
        df["device_family"] = "other"

    return df


def prepare_inference_features(
    df: pd.DataFrame,
    expected_columns: Optional[List[str]] = None
) -> pd.DataFrame:
    """Transform raw inputs through full feature pipeline matching model schema."""
    processed = df.copy()
    processed = extract_time_features(processed)
    processed = extract_amount_features(processed)
    processed = extract_missingness_features(processed)
    processed = extract_email_and_device_features(processed)

    # Velocity placeholders
    for vel_col in ["prior_count", "seconds_since_prev", "prior_mean_amount", "amount_vs_prior_mean"]:
        if vel_col not in processed.columns:
            processed[vel_col] = 0.0

    # Guarantee all expected columns exist with correct types
    if expected_columns:
        for c in expected_columns:
            if c not in processed.columns:
                processed[c] = np.nan

    # Strictly type categorical columns as object (strings or NaN, never numeric float 0.0!)
    for c in CAT_COLUMNS:
        if c in processed.columns:
            # Replace string representations of null with real NaN
            val_series = processed[c].replace(["nan", "None", "<NA>", "missing", ""], np.nan)
            processed[c] = val_series.astype(object)
        else:
            processed[c] = np.nan
            processed[c] = processed[c].astype(object)

    # Frequency columns: DeviceInfo is string object, others are numeric floats
    if "DeviceInfo" in processed.columns:
        processed["DeviceInfo"] = processed["DeviceInfo"].replace(["nan", "None", "<NA>", ""], np.nan).astype(object)
    else:
        processed["DeviceInfo"] = np.nan
        processed["DeviceInfo"] = processed["DeviceInfo"].astype(object)

    for num_f in ["card1", "card2", "addr1"]:
        if num_f in processed.columns:
            processed[num_f] = pd.to_numeric(processed[num_f], errors="coerce").astype(float)
        else:
            processed[num_f] = np.nan

    # All other columns are numeric floats
    for col in processed.columns:
        if col not in CAT_COLUMNS and col != "DeviceInfo":
            processed[col] = pd.to_numeric(processed[col], errors="coerce").astype(float)

    if expected_columns:
        processed = processed[expected_columns]

    return processed
