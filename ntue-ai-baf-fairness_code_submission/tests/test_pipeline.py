"""Unit tests for BAF Fraud & Fairness competition package."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import (
    CATEGORICAL_COLS,
    clean_and_engineer,
    detect_hidden_missing_columns,
)
from src.inference import BAFInferenceEngine
from src.rules import evaluate_apriori_rules
from verify_cases import run_verification

ROOT_DIR = Path(__file__).resolve().parent.parent


def _make_sample_raw_df(n: int = 30) -> pd.DataFrame:
    rng = np.random.RandomState(42)
    df = pd.DataFrame(
        {
            "income": rng.uniform(0.1, 0.9, size=n),
            "name_email_similarity": rng.uniform(0.0, 1.0, size=n),
            "prev_address_months_count": np.where(np.arange(n) % 2 == 0, -1.0, 24.0),
            "current_address_months_count": rng.uniform(5.0, 100.0, size=n),
            "customer_age": np.where(np.arange(n) % 3 == 0, 62.0, 28.0),
            "days_since_request": rng.uniform(0.0, 10.0, size=n),
            "intended_balcon_amount": np.where(np.arange(n) % 2 == 0, -0.8, 35.0),
            "payment_type": rng.choice(["AA", "AB", "AC"], size=n),
            "zip_count_4w": rng.randint(100, 3000, size=n),
            "velocity_6h": np.where(np.arange(n) == 0, -50.0, rng.uniform(100.0, 9000.0, size=n)),
            "velocity_24h": rng.uniform(1000.0, 6000.0, size=n),
            "velocity_4w": rng.uniform(2500.0, 5500.0, size=n),
            "bank_branch_count_8w": rng.randint(0, 20, size=n),
            "date_of_birth_distinct_emails_4w": rng.randint(1, 12, size=n),
            "employment_status": rng.choice(["CA", "CB", "CC"], size=n),
            "credit_risk_score": np.where(np.arange(n) == 1, -120.0, rng.uniform(50.0, 300.0, size=n)),
            "email_is_free": rng.randint(0, 2, size=n),
            "housing_status": rng.choice(["BA", "BC", "BE"], size=n),
            "phone_home_valid": rng.randint(0, 2, size=n),
            "phone_mobile_valid": rng.randint(0, 2, size=n),
            "bank_months_count": np.where(np.arange(n) % 4 == 0, -1.0, 14.0),
            "has_other_cards": rng.randint(0, 2, size=n),
            "proposed_credit_limit": rng.choice([200.0, 500.0, 1500.0], size=n),
            "foreign_request": rng.randint(0, 2, size=n),
            "source": rng.choice(["INTERNET", "TELEAPP"], size=n),
            "session_length_in_minutes": rng.uniform(1.0, 20.0, size=n),
            "device_os": rng.choice(["windows", "linux", "macintosh"], size=n),
            "keep_alive_session": rng.randint(0, 2, size=n),
            "device_distinct_emails_8w": rng.choice([1.0, 2.0], size=n),
            "device_fraud_count": np.zeros(n),
            "month": np.full(n, 0),
            "fraud_bool": np.where(np.arange(n) % 5 == 0, 1, 0),
        }
    )
    return df


def test_clean_and_engineer_sentinel_and_valid_negatives():
    df = _make_sample_raw_df(10)
    cleaned = clean_and_engineer(df, add_domain_features=True, drop_age=False)

    # Sentinel -1 and intended_balcon_amount < 0 become NaN with *_is_missing flags
    assert cleaned.loc[0, "prev_address_months_count_is_missing"] == 1.0
    assert pd.isna(cleaned.loc[0, "prev_address_months_count"])
    assert cleaned.loc[0, "intended_balcon_amount_is_missing"] == 1.0
    assert pd.isna(cleaned.loc[0, "intended_balcon_amount"])

    # Valid negative values in velocity_6h and credit_risk_score MUST be preserved
    assert cleaned.loc[0, "velocity_6h"] == pytest.approx(-50.0)
    assert cleaned.loc[1, "credit_risk_score"] == pytest.approx(-120.0)

    # All 5 domain features exist and are finite
    for col in [
        "velocity_ratio_6h_24h",
        "velocity_ratio_24h_4w",
        "limit_to_income",
        "valid_phone_count",
        "address_stability_ratio",
    ]:
        assert col in cleaned.columns
        assert np.isfinite(cleaned[col]).all()

    detected = detect_hidden_missing_columns(df.iloc[0].to_dict())
    assert "prev_address_months_count" in detected
    assert "intended_balcon_amount" in detected


def test_evaluate_apriori_rules_from_summary():
    with open(ROOT_DIR / "assets" / "results_summary.json", "r", encoding="utf-8") as f:
        summary = json.load(f)
    top_rules = summary["stage3_top10_apriori_rules"]
    quantiles = {"q_vel6": 5000.0, "q_crs": 200.0, "q_lim": 1000.0, "q_km": 1.0}

    risky_row = {
        "customer_age": 60,
        "email_is_free": 1,
        "foreign_request": 0,
        "phone_home_valid": 0,
        "phone_mobile_valid": 1,
        "name_email_similarity": 0.1,
        "velocity_6h": 2000.0,
        "device_distinct_emails_8w": 1.0,
        "prev_address_months_count": -1.0,
        "credit_risk_score": 250.0,
        "proposed_credit_limit": 1500.0,
        "has_other_cards": 0,
    }
    flags, triggered = evaluate_apriori_rules(
        risky_row, km_dist_std=0.2, quantiles=quantiles, top_rules=top_rules
    )
    assert flags["高齡_50歲以上"] is True
    assert flags["無有效市話"] is True
    assert flags["高信用風險分"] is True
    assert len(triggered) >= 3
    # Sorted descending by lift
    lifts = [r["lift"] for r in triggered]
    assert lifts == sorted(lifts, reverse=True)


def test_inference_engine_and_verify_cases_round_trip(tmp_path: Path):
    df_raw = _make_sample_raw_df(40)
    raw_input_cols = [c for c in df_raw.columns if c not in ("fraud_bool", "month")]
    df_feat = clean_and_engineer(df_raw, add_domain_features=True, drop_age=False)
    zero_var_dropped = ["device_fraud_count"]
    X_df = df_feat.drop(columns=["fraud_bool", "month"] + zero_var_dropped)
    y = df_feat["fraud_bool"].to_numpy(dtype=np.int32)

    cat_cols = [c for c in CATEGORICAL_COLS if c in X_df.columns]
    num_cols = [c for c in X_df.columns if c not in cat_cols]
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
        ],
        verbose_feature_names_out=False,
    )
    X_proc = preprocessor.fit_transform(X_df).astype(np.float32)

    best_k = 3
    kmeans = KMeans(n_clusters=best_k, n_init=3, random_state=42).fit(X_proc)
    dmat = kmeans.transform(X_proc)
    d_raw = np.hstack([dmat.min(axis=1, keepdims=True), dmat.mean(axis=1, keepdims=True)]).astype(np.float32)
    dist_scaler = StandardScaler().fit(d_raw)
    d_sc = dist_scaler.transform(d_raw).astype(np.float32)
    ohe_cid = np.eye(best_k, dtype=np.float32)[kmeans.predict(X_proc)]
    X_chain = np.hstack([X_proc, d_sc, ohe_cid]).astype(np.float32)

    clf = HistGradientBoostingClassifier(max_iter=15, min_samples_leaf=5, random_state=42).fit(X_chain, y)

    # Pick row 0 (age 62) and force thresholds around its probability to verify fairness_rescued
    probs = clf.predict_proba(X_chain)[:, 1]
    senior_prob = float(probs[0])
    thresholds = {
        "f1_global": max(0.0, senior_prob - 0.01),
        "f3_young": max(0.0, senior_prob - 0.01),
        "f3_old": min(1.0, senior_prob + 0.05),
        "triage_red_f1": 0.95,
        "triage_yellow_f1": max(0.0, senior_prob - 0.01),
        "triage_red_f3_young": 0.95,
        "triage_yellow_f3_young": max(0.0, senior_prob - 0.01),
        "triage_red_f3_old": 0.95,
        "triage_yellow_f3_old": min(1.0, senior_prob + 0.05),
    }

    with open(ROOT_DIR / "assets" / "results_summary.json", "r", encoding="utf-8") as f:
        top_rules = json.load(f)["stage3_top10_apriori_rules"]

    bundle = {
        "sklearn_version": "1.6.1",
        "seed": 42,
        "best_k": best_k,
        "raw_input_columns": raw_input_cols,
        "zero_var_dropped": zero_var_dropped,
        "preprocessor": preprocessor,
        "kmeans": kmeans,
        "dist_scaler": dist_scaler,
        "model": clf,
        "thresholds": thresholds,
        "apriori_quantiles": {"q_vel6": 5000.0, "q_crs": 200.0, "q_lim": 1000.0, "q_km": 1.0},
        "top_apriori_rules": top_rules,
        "default_record": df_raw[raw_input_cols].iloc[0].to_dict(),
    }
    bundle_path = tmp_path / "baf_model_bundle.joblib"
    joblib.dump(bundle, bundle_path)

    engine = BAFInferenceEngine(bundle_path)
    out = engine.predict_single(df_raw[raw_input_cols].iloc[0].to_dict())
    assert out["f1_flagged"] is True
    assert out["f3_flagged"] is False
    assert out["fairness_rescued"] is True

    # Build a synthetic sample_test_cases.csv and verify run_verification returns 0
    row0 = df_raw.iloc[0].to_dict()
    row0.update(
        {
            "case_id": "SYN_RESCUED",
            "case_title": "Synthetic Senior Rescued",
            "scenario_description": "Test round-trip",
            "expected_f1_flag": True,
            "expected_f3_flag": False,
            "expected_triage_f3": "綠燈-自動通過",
            "true_fraud_bool": int(df_raw.iloc[0]["fraud_bool"]),
        }
    )
    cases_path = tmp_path / "sample_test_cases.csv"
    pd.DataFrame([row0]).to_csv(cases_path, index=False)

    exit_code, rows = run_verification(bundle_path=bundle_path, cases_path=cases_path)
    assert exit_code == 0
    assert rows[0]["status"] == "PASS"


def test_colab_export_notebook_valid_json_and_syntax():
    nb_path = ROOT_DIR / "colab" / "export_inference_bundle.ipynb"
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4
    code_cells = [c for c in data["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 2
    for cell in code_cells:
        lines = [
            line for line in "".join(cell["source"]).splitlines() if not line.lstrip().startswith("!")
        ]
        ast.parse("\n".join(lines))
    cell2_text = "".join(code_cells[1]["source"])
    for mod in ("glob", "os", "sys", "time", "zipfile"):
        assert f"import {mod}" in cell2_text, f"Missing import {mod} in notebook Cell 2"


def test_no_secrets_or_student_id_leaked():
    forbidden_patterns = [
        r"111532020",
        r"黃天駿",
        r"楊景元",
        r"AIza[0-9A-Za-z\-_]{20,}",
        r"sk-[0-9A-Za-z]{20,}",
    ]
    scan_exts = {".py", ".md", ".ipynb", ".json", ".txt"}
    for p in ROOT_DIR.rglob("*"):
        if ".venv" in p.parts or "__pycache__" in p.parts or not p.is_file():
            continue
        if p.suffix.lower() not in scan_exts or p.name == "test_pipeline.py":
            continue
        content = p.read_text(encoding="utf-8", errors="ignore")
        for pat in forbidden_patterns:
            assert not re.search(pat, content), f"Found forbidden pattern {pat} in {p}"


def test_explain_single_returns_valid_attributions(tmp_path: Path):
    df_raw = _make_sample_raw_df(40)
    raw_input_cols = [c for c in df_raw.columns if c not in ("fraud_bool", "month")]
    df_feat = clean_and_engineer(df_raw, add_domain_features=True, drop_age=False)
    zero_var_dropped = ["device_fraud_count"]
    X_df = df_feat.drop(columns=["fraud_bool", "month"] + zero_var_dropped)
    y = df_feat["fraud_bool"].to_numpy(dtype=np.int32)

    cat_cols = [c for c in CATEGORICAL_COLS if c in X_df.columns]
    num_cols = [c for c in X_df.columns if c not in cat_cols]
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
        ],
        verbose_feature_names_out=False,
    )
    X_proc = preprocessor.fit_transform(X_df).astype(np.float32)

    best_k = 3
    kmeans = KMeans(n_clusters=best_k, n_init=3, random_state=42).fit(X_proc)
    dmat = kmeans.transform(X_proc)
    d_raw = np.hstack([dmat.min(axis=1, keepdims=True), dmat.mean(axis=1, keepdims=True)]).astype(np.float32)
    dist_scaler = StandardScaler().fit(d_raw)
    d_sc = dist_scaler.transform(d_raw).astype(np.float32)
    ohe_cid = np.eye(best_k, dtype=np.float32)[kmeans.predict(X_proc)]
    X_chain = np.hstack([X_proc, d_sc, ohe_cid]).astype(np.float32)

    clf = HistGradientBoostingClassifier(max_iter=20, min_samples_leaf=3, random_state=42).fit(X_chain, y)
    bundle = {
        "sklearn_version": "1.6.1",
        "seed": 42,
        "best_k": best_k,
        "raw_input_columns": raw_input_cols,
        "zero_var_dropped": zero_var_dropped,
        "preprocessor": preprocessor,
        "kmeans": kmeans,
        "dist_scaler": dist_scaler,
        "model": clf,
        "thresholds": {"f1_global": 0.2, "f3_young": 0.2, "f3_old": 0.3},
        "apriori_quantiles": {"q_vel6": 5000.0, "q_crs": 200.0, "q_lim": 1000.0, "q_km": 1.0},
        "top_apriori_rules": [],
        "default_record": df_raw[raw_input_cols].iloc[0].to_dict(),
    }
    bundle_path = tmp_path / "baf_model_bundle.joblib"
    joblib.dump(bundle, bundle_path)

    engine = BAFInferenceEngine(bundle_path)
    attributions = engine.explain_single(df_raw[raw_input_cols].iloc[1].to_dict(), top_n=8)
    assert isinstance(attributions, list)
    assert len(attributions) <= 8
    for item in attributions:
        assert np.isfinite(item["delta_prob"])
        assert abs(item["delta_prob"]) >= 1e-4
        assert item["direction"] == ("increase" if item["delta_prob"] > 0 else "decrease")
    abs_deltas = [abs(item["delta_prob"]) for item in attributions]
    assert abs_deltas == sorted(abs_deltas, reverse=True)
