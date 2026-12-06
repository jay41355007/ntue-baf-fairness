"""Stage 0 & Stage 1 shared preprocessing and K-Means anomaly feature extraction."""

from __future__ import annotations

import numpy as np
import pandas as pd

SENTINEL_NEG1_COLS = [
    "prev_address_months_count",
    "current_address_months_count",
    "bank_months_count",
    "session_length_in_minutes",
    "device_distinct_emails_8w",
]
NEG_AS_MISSING_COLS = ["intended_balcon_amount"]
VALID_NEGATIVE_COLS = [
    "velocity_6h",
    "velocity_24h",
    "velocity_4w",
    "credit_risk_score",
]
CATEGORICAL_COLS = [
    "payment_type",
    "employment_status",
    "housing_status",
    "source",
    "device_os",
]


def detect_hidden_missing_columns(raw_row: dict) -> list[str]:
    """Return raw sentinel columns that carry hidden missing codes (-1 or < 0)."""
    detected: list[str] = []
    for col in SENTINEL_NEG1_COLS:
        val = raw_row.get(col)
        if val is not None and not pd.isna(val) and float(val) == -1.0:
            detected.append(col)
    for col in NEG_AS_MISSING_COLS + ["customer_age"]:
        val = raw_row.get(col)
        if val is not None and not pd.isna(val) and float(val) < 0.0:
            detected.append(col)
    return detected


def clean_and_engineer(
    df: pd.DataFrame,
    add_domain_features: bool = True,
    drop_age: bool = False,
) -> pd.DataFrame:
    """
    Leakage-free row-wise cleaning and domain feature engineering matching Notebook Cell 4:
    1. Flag sentinel -1 and intended_balcon_amount < 0 as *_is_missing, then replace with NaN.
    2. Preserve legitimate negative values in velocity_* and credit_risk_score.
    3. Compute single-row domain ratios without cross-row statistics.
    """
    out = df.copy()

    for col in SENTINEL_NEG1_COLS:
        if col in out.columns:
            out[f"{col}_is_missing"] = (out[col] == -1).astype(np.float32)
            out.loc[out[col] == -1, col] = np.nan

    if "intended_balcon_amount" in out.columns:
        out["intended_balcon_amount_is_missing"] = (
            out["intended_balcon_amount"] < 0
        ).astype(np.float32)
        out.loc[out["intended_balcon_amount"] < 0, "intended_balcon_amount"] = np.nan

    if "customer_age" in out.columns:
        out.loc[out["customer_age"] < 0, "customer_age"] = np.nan

    if add_domain_features:
        v6 = np.clip(out["velocity_6h"].to_numpy(dtype=np.float64), 0.0, None)
        v24 = np.clip(out["velocity_24h"].to_numpy(dtype=np.float64), 0.0, None)
        v4w = np.clip(out["velocity_4w"].to_numpy(dtype=np.float64), 0.0, None)
        out["velocity_ratio_6h_24h"] = (v6 / (v24 + 1.0)).astype(np.float32)
        out["velocity_ratio_24h_4w"] = (v24 / (v4w + 1.0)).astype(np.float32)

        inc_safe = np.clip(out["income"].to_numpy(dtype=np.float64), 0.05, None)
        out["limit_to_income"] = (
            out["proposed_credit_limit"].to_numpy(dtype=np.float64) / inc_safe
        ).astype(np.float32)
        out["valid_phone_count"] = (
            out["phone_home_valid"] + out["phone_mobile_valid"]
        ).astype(np.float32)

        prev_addr = out["prev_address_months_count"].fillna(0.0).to_numpy(dtype=np.float64)
        curr_addr = out["current_address_months_count"].fillna(0.0).to_numpy(dtype=np.float64)
        out["address_stability_ratio"] = (
            curr_addr / (prev_addr + curr_addr + 1.0)
        ).astype(np.float32)

    if drop_age and "customer_age" in out.columns:
        out = out.drop(columns=["customer_age"])

    return out


def extract_kmeans_features(
    X_proc: np.ndarray,
    kmeans,
    dist_scaler,
    best_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute Stage 1 K-Means anomaly features:
    - Scaled nearest-cluster distance and mean-cluster distance
    - One-hot cluster assignment of width `best_k`
    Returns (km_features_concat, raw_min_dist).
    """
    dmat = kmeans.transform(X_proc)
    d_min = dmat.min(axis=1, keepdims=True)
    d_mean = dmat.mean(axis=1, keepdims=True)
    d_raw = np.hstack([d_min, d_mean]).astype(np.float32)
    d_scaled = dist_scaler.transform(d_raw).astype(np.float32)

    cid = kmeans.predict(X_proc)
    ohe_cid = np.eye(best_k, dtype=np.float32)[cid]
    return np.hstack([d_scaled, ohe_cid]).astype(np.float32), d_min[:, 0]
