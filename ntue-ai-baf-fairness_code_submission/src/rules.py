"""Stage 3 semantic Apriori risk flags and white-box rule evaluation."""

from __future__ import annotations

from typing import Any


def compute_semantic_flags(
    row_dict: dict[str, Any],
    km_dist_std: float,
    quantiles: dict[str, float],
) -> dict[str, bool]:
    """Evaluate the 13 semantic boolean risk items defined in Notebook Cell 8."""
    return {
        "高齡_50歲以上": float(row_dict.get("customer_age", 0)) >= 50,
        "免費電子信箱": int(row_dict.get("email_is_free", 0)) == 1,
        "海外申請": int(row_dict.get("foreign_request", 0)) == 1,
        "無有效市話": int(row_dict.get("phone_home_valid", 1)) == 0,
        "無有效手機": int(row_dict.get("phone_mobile_valid", 1)) == 0,
        "低姓名信箱相似度": float(row_dict.get("name_email_similarity", 1.0)) < 0.25,
        "高短時申辦速度": float(row_dict.get("velocity_6h", 0.0)) >= float(quantiles["q_vel6"]),
        "多組裝置信箱": float(row_dict.get("device_distinct_emails_8w", 1.0)) > 1.0,
        "前地址未填_負1": float(row_dict.get("prev_address_months_count", 0.0)) == -1.0,
        "高信用風險分": float(row_dict.get("credit_risk_score", 0.0)) >= float(quantiles["q_crs"]),
        "KMeans高異常距離": float(km_dist_std) >= float(quantiles["q_km"]),
        "高申請額度": float(row_dict.get("proposed_credit_limit", 0.0)) >= float(quantiles["q_lim"]),
        "未持有他行卡": int(row_dict.get("has_other_cards", 1)) == 0,
    }


def evaluate_apriori_rules(
    row_dict: dict[str, Any],
    km_dist_std: float,
    quantiles: dict[str, float],
    top_rules: list[dict[str, Any]],
) -> tuple[dict[str, bool], list[dict[str, Any]]]:
    """Return all 13 semantic flags and triggered Apriori rules sorted by Lift descending."""
    flags = compute_semantic_flags(row_dict, km_dist_std, quantiles)
    triggered: list[dict[str, Any]] = []
    for rule in top_rules:
        antecedent_str = str(rule.get("antecedent_str", "")).strip()
        if not antecedent_str:
            continue
        items = [part.strip() for part in antecedent_str.split("＋") if part.strip()]
        if items and all(flags.get(item, False) for item in items):
            triggered.append(rule)

    triggered.sort(key=lambda r: float(r.get("lift", 0.0)), reverse=True)
    return flags, triggered
