"""CLI verification script for curated Month 7 blind-test cases (Input -> Expected -> Actual)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from src.inference import BAFInferenceEngine

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_BUNDLE = ROOT_DIR / "artifacts" / "baf_model_bundle.joblib"
DEFAULT_CASES = ROOT_DIR / "artifacts" / "sample_test_cases.csv"


def run_verification(
    bundle_path: Path = DEFAULT_BUNDLE,
    cases_path: Path = DEFAULT_CASES,
) -> tuple[int, list[dict]]:
    """
    Evaluate all cases in `cases_path` against `bundle_path`.
    Returns (exit_code, rows):
      - exit_code = 2 if artifacts are missing
      - exit_code = 0 if all cases PASS
      - exit_code = 1 if any case FAILS
    """
    if not bundle_path.is_file() or not cases_path.is_file():
        print("=" * 72)
        print("[尚未放入推論模型或測試案例檔]")
        if not bundle_path.is_file():
            print(f"  缺少模型檔：{bundle_path}")
        if not cases_path.is_file():
            print(f"  缺少測試檔：{cases_path}")
        print("\n請依下列 3 步驟完成匯出（約 3 分鐘）：")
        print("  1. 將 colab/export_inference_bundle.ipynb 上傳至 Google Colab 執行。")
        print("  2. 下載產出的 baf_inference_bundle.zip 並解壓縮。")
        print("  3. 將 baf_model_bundle.joblib 與 sample_test_cases.csv 放入 artifacts/ 目錄。")
        print("  完成後再次執行：python verify_cases.py")
        print("=" * 72)
        return 2, []

    engine = BAFInferenceEngine(bundle_path)
    cases_df = pd.read_csv(cases_path)
    preds = engine.predict_batch(cases_df)

    rows: list[dict] = []
    all_pass = True
    for i, pred in enumerate(preds):
        raw = cases_df.iloc[i]
        case_id = str(raw.get("case_id", f"CASE_{i+1:02d}"))
        age = int(float(raw.get("customer_age", 0)))
        true_lbl = int(raw.get("true_fraud_bool", raw.get("fraud_bool", -1)))
        exp_f1 = bool(raw.get("expected_f1_flag"))
        exp_f3 = bool(raw.get("expected_f3_flag"))
        exp_triage = str(raw.get("expected_triage_f3", ""))

        matched = (
            pred["f1_flagged"] == exp_f1
            and pred["f3_flagged"] == exp_f3
            and (not exp_triage or pred["f3_triage"] == exp_triage)
        )
        if not matched:
            all_pass = False

        rows.append(
            {
                "case_id": case_id,
                "age": age,
                "true_label": "詐騙(1)" if true_lbl == 1 else "正常(0)",
                "prob": pred["fraud_prob"],
                "f1_actual": "攔截" if pred["f1_flagged"] else "放行",
                "f3_actual": "攔截" if pred["f3_flagged"] else "放行",
                "f3_triage": pred["f3_triage"],
                "expected": f"F1={'攔截' if exp_f1 else '放行'} / F3={'攔截' if exp_f3 else '放行'} ({exp_triage})",
                "status": "PASS" if matched else "FAIL",
                "rescued": pred["fairness_rescued"],
            }
        )

    header = (
        f"{'Case ID':<27} | {'年齡':>4} | {'真實標籤':<7} | {'機率':>7} | "
        f"{'F1判定':<6} | {'F3判定':<6} | {'F3分流':<16} | {'結果':<4}"
    )
    print("=" * len(header))
    print("打詐不誤殺｜Month 7 盲測可查驗案例驗證報告")
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['case_id']:<27} | {r['age']:>4d} | {r['true_label']:<7} | "
            f"{r['prob']:>7.4f} | {r['f1_actual']:<6} | {r['f3_actual']:<6} | "
            f"{r['f3_triage']:<16} | {r['status']:<4}"
        )
    print("-" * len(header))
    passed = sum(1 for r in rows if r["status"] == "PASS")
    rescued_cnt = sum(1 for r in rows if r["rescued"])
    print(f"總計案例：{len(rows)} 筆 | 驗證通過：{passed}/{len(rows)} | 高齡誤殺平反案例：{rescued_cnt} 筆")
    return (0 if all_pass else 1), rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify BAF curated blind-test cases.")
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE, help="Path to joblib model bundle")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES, help="Path to curated test cases CSV")
    args = parser.parse_args()
    code, _ = run_verification(bundle_path=args.bundle, cases_path=args.cases)
    return code


if __name__ == "__main__":
    sys.exit(main())
