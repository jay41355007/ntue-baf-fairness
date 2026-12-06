"""Lightweight inference engine for the exported BAF fraud & fairness model bundle."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.features import (
    clean_and_engineer,
    detect_hidden_missing_columns,
    extract_kmeans_features,
)
from src.rules import evaluate_apriori_rules

DEFAULT_BUNDLE_PATH = (
    Path(__file__).resolve().parent.parent / "artifacts" / "baf_model_bundle.joblib"
)

EXPLAIN_FEATURES: list[tuple[str, str]] = [
    ("customer_age", "申請人年齡"),
    ("housing_status", "居住情況分類"),
    ("phone_home_valid", "室內電話驗證"),
    ("phone_mobile_valid", "手機驗證"),
    ("email_is_free", "免費電子信箱"),
    ("name_email_similarity", "姓名信箱相符度"),
    ("has_other_cards", "持有他行信用卡"),
    ("income", "年收入水準"),
    ("credit_risk_score", "信用風險分數"),
    ("proposed_credit_limit", "申請信用額度"),
    ("current_address_months_count", "現居地址月數"),
    ("prev_address_months_count", "前地址月數"),
    ("bank_months_count", "原銀行往來月數"),
    ("device_os", "申辦裝置系統"),
    ("velocity_6h", "近6小時申辦熱度"),
]


def _assign_triage(prob: float, tau_red: float, tau_yellow: float) -> str:
    if prob >= tau_red:
        return "紅燈-即時攔截"
    if prob >= tau_yellow:
        return "黃燈-OTP/KYC覆核"
    return "綠燈-自動通過"


class BAFInferenceEngine:
    """Loads the exported preprocessing, K-Means, HistGBM, thresholds, and Apriori rules."""

    def __init__(self, bundle_path: str | Path = DEFAULT_BUNDLE_PATH) -> None:
        self.bundle_path = Path(bundle_path)
        if not self.bundle_path.is_file():
            raise FileNotFoundError(
                f"找不到模型匯出檔：{self.bundle_path}。"
                "請先在 Google Colab 執行 colab/export_inference_bundle.ipynb（約 3 分鐘），"
                "並將產出的 baf_model_bundle.joblib 放入 artifacts/ 目錄。"
            )
        self.bundle: dict[str, Any] = joblib.load(self.bundle_path)
        self.preprocessor = self.bundle["preprocessor"]
        self.kmeans = self.bundle["kmeans"]
        self.dist_scaler = self.bundle["dist_scaler"]
        self.best_k = int(self.bundle["best_k"])
        self.model = self.bundle["model"]
        self.raw_input_columns: list[str] = list(self.bundle["raw_input_columns"])
        self.zero_var_dropped: list[str] = list(self.bundle.get("zero_var_dropped", []))
        self.thresholds: dict[str, float] = {
            k: float(v) for k, v in self.bundle["thresholds"].items()
        }
        self.apriori_quantiles: dict[str, float] = {
            k: float(v) for k, v in self.bundle["apriori_quantiles"].items()
        }
        self.top_apriori_rules: list[dict[str, Any]] = list(
            self.bundle.get("top_apriori_rules", [])
        )
        self.default_record: dict[str, Any] = dict(self.bundle.get("default_record", {}))

    @classmethod
    def is_available(cls, bundle_path: str | Path = DEFAULT_BUNDLE_PATH) -> bool:
        return Path(bundle_path).is_file()

    def predict_batch(self, df_raw: pd.DataFrame) -> list[dict[str, Any]]:
        """Run Stage 0 -> Stage 1 -> Stage 2 -> Stage 3/4 inference for a batch DataFrame."""
        if df_raw.empty:
            return []

        df_in = df_raw.copy()
        for col in self.raw_input_columns:
            if col not in df_in.columns:
                df_in[col] = self.default_record.get(col, np.nan)

        df_feat = clean_and_engineer(df_in, add_domain_features=True, drop_age=False)
        drop_cols = ["fraud_bool", "month"] + self.zero_var_dropped
        X_df = df_feat.drop(columns=[c for c in drop_cols if c in df_feat.columns])

        if hasattr(self.preprocessor, "feature_names_in_"):
            expected_cols = list(self.preprocessor.feature_names_in_)
            X_df = X_df[expected_cols]

        X_proc = self.preprocessor.transform(X_df).astype(np.float32)
        km_feats, raw_min_dist = extract_kmeans_features(
            X_proc, self.kmeans, self.dist_scaler, self.best_k
        )
        X_chain = np.hstack([X_proc, km_feats]).astype(np.float32)
        probs = self.model.predict_proba(X_chain)[:, 1]

        thr_f1 = self.thresholds["f1_global"]
        thr_f3_young = self.thresholds["f3_young"]
        thr_f3_old = self.thresholds["f3_old"]

        tau_red_f1 = self.thresholds.get("triage_red_f1", max(thr_f1 * 1.5, thr_f1 + 0.05))
        tau_yellow_f1 = self.thresholds.get("triage_yellow_f1", thr_f1)

        results: list[dict[str, Any]] = []
        records = df_in.to_dict(orient="records")
        for idx, row_dict in enumerate(records):
            prob = float(probs[idx])
            age_val = float(row_dict.get("customer_age", 30))
            is_senior = age_val >= 50.0
            age_group = "≥50歲（高齡組）" if is_senior else "<50歲（中青年組）"

            thr_f3 = thr_f3_old if is_senior else thr_f3_young
            tau_red_f3 = (
                self.thresholds.get("triage_red_f3_old", max(thr_f3_old * 1.5, thr_f3_old + 0.05))
                if is_senior
                else self.thresholds.get("triage_red_f3_young", max(thr_f3_young * 1.5, thr_f3_young + 0.05))
            )
            tau_yellow_f3 = (
                self.thresholds.get("triage_yellow_f3_old", thr_f3_old)
                if is_senior
                else self.thresholds.get("triage_yellow_f3_young", thr_f3_young)
            )

            f1_flagged = prob >= thr_f1
            f3_flagged = prob >= thr_f3
            f1_triage = _assign_triage(prob, tau_red_f1, tau_yellow_f1)
            f3_triage = _assign_triage(prob, tau_red_f3, tau_yellow_f3)
            fairness_rescued = bool(is_senior and f1_flagged and not f3_flagged)

            km_dist_std = float(km_feats[idx, 0])
            km_dist_raw = float(raw_min_dist[idx])
            km_cluster_id = int(np.argmax(km_feats[idx, 2:]))

            semantic_flags, triggered_rules = evaluate_apriori_rules(
                row_dict, km_dist_std, self.apriori_quantiles, self.top_apriori_rules
            )
            hidden_missing = detect_hidden_missing_columns(row_dict)

            results.append(
                {
                    "fraud_prob": prob,
                    "age_group": age_group,
                    "is_senior": is_senior,
                    "km_dist_raw": km_dist_raw,
                    "km_dist_std": km_dist_std,
                    "km_cluster_id": km_cluster_id,
                    "f1_threshold": thr_f1,
                    "f1_flagged": bool(f1_flagged),
                    "f1_triage": f1_triage,
                    "f3_threshold": thr_f3,
                    "f3_flagged": bool(f3_flagged),
                    "f3_triage": f3_triage,
                    "fairness_rescued": fairness_rescued,
                    "semantic_flags": semantic_flags,
                    "triggered_rules": triggered_rules,
                    "hidden_missing_detected": hidden_missing,
                }
            )
        return results

    def predict_single(self, raw_row: dict[str, Any]) -> dict[str, Any]:
        """Run inference for a single raw application record."""
        merged = {**self.default_record, **raw_row}
        df_one = pd.DataFrame([merged])
        return self.predict_batch(df_one)[0]

    def explain_single(
        self, raw_row: dict[str, Any], top_n: int = 8
    ) -> list[dict[str, Any]]:
        """
        Compute fast vectorized local occlusion attribution for a single applicant.
        Replaces each feature one-at-a-time with the training baseline (`default_record`)
        and measures `delta_prob = base_prob - occluded_prob`.
        """
        base_row = {**self.default_record, **raw_row}
        active_features = [
            (feat, label)
            for feat, label in EXPLAIN_FEATURES
            if feat in self.default_record and feat in base_row
        ]
        if not active_features:
            return []

        batch_rows = [base_row]
        for feat, _ in active_features:
            perturbed = dict(base_row)
            perturbed[feat] = self.default_record[feat]
            batch_rows.append(perturbed)

        preds = self.predict_batch(pd.DataFrame(batch_rows))
        base_prob = float(preds[0]["fraud_prob"])

        attributions: list[dict[str, Any]] = []
        for idx, (feat, label) in enumerate(active_features, start=1):
            occluded_prob = float(preds[idx]["fraud_prob"])
            delta_prob = base_prob - occluded_prob
            if abs(delta_prob) < 1e-4:
                continue
            attributions.append(
                {
                    "feature": feat,
                    "label": label,
                    "raw_value": base_row[feat],
                    "delta_prob": float(delta_prob),
                    "direction": "increase" if delta_prob > 0 else "decrease",
                }
            )

        attributions.sort(key=lambda item: abs(item["delta_prob"]), reverse=True)
        return attributions[:top_n]
