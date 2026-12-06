"""
3-Minute Colab Lightweight Export Script
======================================
Trains ONLY the final winning pipeline (Stage 0 -> Stage 1 K-Means -> Stage 2 HistGBM)
on Base.csv, verifies parity on Month 7 blind test, curates 6 real Month 7 test cases,
and exports `baf_model_bundle.joblib` + `sample_test_cases.csv` into `baf_inference_bundle.zip`.
"""

import glob
import os
import subprocess
import sys
import time
import zipfile

# 1. Pin scikit-learn==1.6.1 for cross-platform joblib compatibility with local Windows .venv
TARGET_SKLEARN = "1.6.1"
try:
    import sklearn

    current_sk = sklearn.__version__
except ImportError:
    current_sk = None

if current_sk != TARGET_SKLEARN:
    print(f"目前 scikit-learn={current_sk}，安裝對齊版本 {TARGET_SKLEARN}...")
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", f"scikit-learn=={TARGET_SKLEARN}"]
    )

for pkg in ["kagglehub", "mlxtend", "joblib"]:
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import joblib
import kagglehub
import numpy as np
import pandas as pd
import sklearn
from mlxtend.frequent_patterns import apriori, association_rules
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

print(f"環境就緒：Python {sys.version.split()[0]} | scikit-learn {sklearn.__version__}")

SEED = 42
np.random.seed(SEED)

SENTINEL_NEG1_COLS = [
    "prev_address_months_count",
    "current_address_months_count",
    "bank_months_count",
    "session_length_in_minutes",
    "device_distinct_emails_8w",
]
CATEGORICAL_COLS = [
    "payment_type",
    "employment_status",
    "housing_status",
    "source",
    "device_os",
]


def clean_and_engineer(
    df: pd.DataFrame, add_domain_features: bool = True, drop_age: bool = False
) -> pd.DataFrame:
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


def download_baf_base() -> str:
    try:
        from google.colab import userdata

        for key_name in ["KAGGLE_USERNAME", "KAGGLE_KEY"]:
            try:
                val = userdata.get(key_name)
                if val:
                    os.environ[key_name] = val
            except Exception:
                pass
    except ImportError:
        pass

    downloaded = kagglehub.dataset_download(
        "sgpjesus/bank-account-fraud-dataset-neurips-2022", path="Base.csv"
    )
    if os.path.isfile(downloaded):
        return downloaded
    candidate = os.path.join(downloaded, "Base.csv")
    if os.path.isfile(candidate):
        return candidate
    matches = glob.glob(os.path.join(downloaded, "**", "Base.csv"), recursive=True)
    if matches:
        return matches[0]
    raise FileNotFoundError(f"找不到 Base.csv：{downloaded}")


def find_threshold_at_fpr(y_val_in, y_val_score, target_fpr=0.05) -> float:
    fpr_arr, _, thr_arr = roc_curve(y_val_in, y_val_score)
    valid = np.where(fpr_arr <= target_fpr)[0]
    idx = valid[-1] if len(valid) > 0 else 0
    return float(thr_arr[idx])


def main():
    t_start = time.time()
    print("[1/5] 下載 Base.csv ...")
    base_csv_path = download_baf_base()
    df_base = pd.read_csv(base_csv_path)
    raw_input_columns = [c for c in df_base.columns if c not in ("fraud_bool", "month")]

    # 紀錄合法預設代表值（提供互動式介面初始表單使用）
    train_raw_df = df_base[df_base["month"] <= 5]
    default_record = {}
    for col in raw_input_columns:
        if col in CATEGORICAL_COLS:
            default_record[col] = str(train_raw_df[col].mode(dropna=True).iloc[0])
        else:
            default_record[col] = float(train_raw_df[col].median())

    print("[2/5] Stage 0 防洩漏時序前處理 (M0-5 / M6 / M7)...")
    df_feat = clean_and_engineer(df_base, add_domain_features=True, drop_age=False)
    train_df = df_feat[df_feat["month"] <= 5].copy()
    val_df = df_feat[df_feat["month"] == 6].copy()
    test_df = df_feat[df_feat["month"] == 7].copy()

    raw_val_age = df_base.loc[df_base["month"] == 6, "customer_age"].to_numpy()
    raw_test_age = df_base.loc[df_base["month"] == 7, "customer_age"].to_numpy()
    test_raw_df = df_base[df_base["month"] == 7].reset_index(drop=True)

    y_tr = train_df["fraud_bool"].to_numpy(dtype=np.int32)
    y_va = val_df["fraud_bool"].to_numpy(dtype=np.int32)
    y_te = test_df["fraud_bool"].to_numpy(dtype=np.int32)

    drop_cols = ["fraud_bool", "month"]
    zero_var_train = [
        c for c in train_df.columns if c not in drop_cols and train_df[c].nunique(dropna=False) <= 1
    ]
    drop_cols_all = drop_cols + zero_var_train

    X_tr_df = train_df.drop(columns=drop_cols_all)
    X_va_df = val_df.drop(columns=drop_cols_all)
    X_te_df = test_df.drop(columns=drop_cols_all)

    cat_cols = [c for c in CATEGORICAL_COLS if c in X_tr_df.columns]
    num_cols = [c for c in X_tr_df.columns if c not in cat_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                num_cols,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            ),
        ],
        verbose_feature_names_out=False,
    )

    X_tr = preprocessor.fit_transform(X_tr_df).astype(np.float32)
    X_va = preprocessor.transform(X_va_df).astype(np.float32)
    X_te = preprocessor.transform(X_te_df).astype(np.float32)

    print("[3/5] Stage 1 K-Means 正常行為分群 (K=5, 完全對齊原 RNG 序列)...")
    rng_km = np.random.RandomState(SEED)
    norm_idx = np.where(y_tr == 0)[0]
    # 保留與完整實驗 Notebook Cell 6 相同的第一次抽樣呼叫，以對齊亂數種子狀態
    _ = rng_km.choice(norm_idx, size=min(100000, len(norm_idx)), replace=False)
    fit_sample = X_tr[rng_km.choice(norm_idx, size=min(150000, len(norm_idx)), replace=False)]

    best_k = 5
    final_km = KMeans(n_clusters=best_k, init="k-means++", n_init=10, random_state=SEED)
    final_km.fit(fit_sample)

    def extract_km(X_mat):
        dmat = final_km.transform(X_mat)
        d_min = dmat.min(axis=1, keepdims=True)
        d_mean = dmat.mean(axis=1, keepdims=True)
        cid = final_km.predict(X_mat)
        ohe_cid = np.eye(best_k, dtype=np.float32)[cid]
        return np.hstack([d_min, d_mean]).astype(np.float32), ohe_cid

    tr_d, tr_cid = extract_km(X_tr)
    va_d, va_cid = extract_km(X_va)
    te_d, te_cid = extract_km(X_te)

    dist_scaler = StandardScaler()
    tr_d_sc = dist_scaler.fit_transform(tr_d).astype(np.float32)
    va_d_sc = dist_scaler.transform(va_d).astype(np.float32)
    te_d_sc = dist_scaler.transform(te_d).astype(np.float32)

    X_tr_chain = np.hstack([X_tr, tr_d_sc, tr_cid]).astype(np.float32)
    X_va_chain = np.hstack([X_va, va_d_sc, va_cid]).astype(np.float32)
    X_te_chain = np.hstack([X_te, te_d_sc, te_cid]).astype(np.float32)

    print("[4/5] Stage 2 訓練 HistGBM 冠軍模型並計算 M6 門檻 + Apriori 規則...")
    hgb_clf = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=100,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=SEED,
    )
    hgb_clf.fit(X_tr_chain, y_tr)
    s_va = hgb_clf.predict_proba(X_va_chain)[:, 1]
    s_te = hgb_clf.predict_proba(X_te_chain)[:, 1]

    val_old_mask = raw_val_age >= 50
    test_old_mask = raw_test_age >= 50

    thr_f1 = find_threshold_at_fpr(y_va, s_va, target_fpr=0.05)
    thr_f3_young = find_threshold_at_fpr(y_va[~val_old_mask], s_va[~val_old_mask], target_fpr=0.05)
    thr_f3_old = find_threshold_at_fpr(y_va[val_old_mask], s_va[val_old_mask], target_fpr=0.05)

    thresholds = {
        "f1_global": thr_f1,
        "f3_young": thr_f3_young,
        "f3_old": thr_f3_old,
        "triage_red_f1": find_threshold_at_fpr(y_va, s_va, target_fpr=0.01),
        "triage_yellow_f1": find_threshold_at_fpr(y_va, s_va, target_fpr=0.06),
        "triage_red_f3_young": find_threshold_at_fpr(y_va[~val_old_mask], s_va[~val_old_mask], target_fpr=0.01),
        "triage_yellow_f3_young": find_threshold_at_fpr(y_va[~val_old_mask], s_va[~val_old_mask], target_fpr=0.06),
        "triage_red_f3_old": find_threshold_at_fpr(y_va[val_old_mask], s_va[val_old_mask], target_fpr=0.01),
        "triage_yellow_f3_old": find_threshold_at_fpr(y_va[val_old_mask], s_va[val_old_mask], target_fpr=0.06),
    }

    # 驗證 Month 7 指標是否與完整實驗一致
    pred_f1 = (s_te >= thr_f1).astype(int)
    thr_f3_vec = np.where(test_old_mask, thr_f3_old, thr_f3_young)
    pred_f3 = (s_te >= thr_f3_vec).astype(int)

    def _fpr(yt, yp):
        tn, fp, _, _ = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
        return float(fp / (fp + tn + 1e-12))

    f1_fpr_old = _fpr(y_te[test_old_mask], pred_f1[test_old_mask])
    f3_fpr_young = _fpr(y_te[~test_old_mask], pred_f3[~test_old_mask])
    f3_fpr_old = _fpr(y_te[test_old_mask], pred_f3[test_old_mask])
    pe_f3 = min(f3_fpr_young, f3_fpr_old) / (max(f3_fpr_young, f3_fpr_old) + 1e-12)
    print(
        f"Month 7 盲測對齊檢查 -> ROC-AUC={roc_auc_score(y_te, s_te):.4f} | "
        f"PR-AUC={average_precision_score(y_te, s_te):.4f} | "
        f"F1高齡FPR={f1_fpr_old:.4f} -> F3高齡FPR={f3_fpr_old:.4f} | F3 PE Ratio={pe_f3:.4f}"
    )

    # Apriori 分位數與 Top 10 規則
    train_raw_m05 = df_base[df_base["month"] <= 5].reset_index(drop=True)
    apr_idx = train_test_split(
        np.arange(len(train_raw_m05)),
        train_size=min(100000, len(train_raw_m05)),
        stratify=train_raw_m05["fraud_bool"],
        random_state=SEED,
    )[0]
    df_apr_src = train_raw_m05.iloc[apr_idx].copy()
    km_dist_apr = tr_d_sc[apr_idx, 0]

    apriori_quantiles = {
        "q_vel6": float(np.quantile(df_apr_src["velocity_6h"], 0.85)),
        "q_crs": float(np.quantile(df_apr_src["credit_risk_score"], 0.85)),
        "q_lim": float(np.quantile(df_apr_src["proposed_credit_limit"], 0.85)),
        "q_km": float(np.quantile(km_dist_apr, 0.85)),
    }

    basket = pd.DataFrame(
        {
            "高齡_50歲以上": (df_apr_src["customer_age"].to_numpy() >= 50),
            "免費電子信箱": (df_apr_src["email_is_free"].to_numpy() == 1),
            "海外申請": (df_apr_src["foreign_request"].to_numpy() == 1),
            "無有效市話": (df_apr_src["phone_home_valid"].to_numpy() == 0),
            "無有效手機": (df_apr_src["phone_mobile_valid"].to_numpy() == 0),
            "低姓名信箱相似度": (df_apr_src["name_email_similarity"].to_numpy() < 0.25),
            "高短時申辦速度": (df_apr_src["velocity_6h"].to_numpy() >= apriori_quantiles["q_vel6"]),
            "多組裝置信箱": (df_apr_src["device_distinct_emails_8w"].to_numpy() > 1),
            "前地址未填_負1": (df_apr_src["prev_address_months_count"].to_numpy() == -1),
            "高信用風險分": (df_apr_src["credit_risk_score"].to_numpy() >= apriori_quantiles["q_crs"]),
            "KMeans高異常距離": (km_dist_apr >= apriori_quantiles["q_km"]),
            "高申請額度": (df_apr_src["proposed_credit_limit"].to_numpy() >= apriori_quantiles["q_lim"]),
            "未持有他行卡": (df_apr_src["has_other_cards"].to_numpy() == 0),
            "Fraud_詐騙": (df_apr_src["fraud_bool"].to_numpy() == 1),
        }
    ).astype(bool)

    freq_items = apriori(basket, min_support=0.001, use_colnames=True, max_len=4, low_memory=True)
    rules = association_rules(freq_items, metric="lift", min_threshold=1.5)
    fraud_rules = rules[rules["consequents"] == frozenset({"Fraud_詐騙"})].copy()
    fraud_rules["antecedent_str"] = fraud_rules["antecedents"].apply(
        lambda s: " ＋ ".join(sorted(list(s)))
    )
    fraud_rules = fraud_rules.sort_values("lift", ascending=False).head(10).reset_index(drop=True)
    top_apriori_rules = fraud_rules[["antecedent_str", "support", "confidence", "lift"]].to_dict(
        orient="records"
    )

    print("[5/5] 挑選 6 筆真實 Month 7 可查驗案例並打包匯出...")

    def count_rules_hit(i_row: int) -> int:
        row = test_raw_df.iloc[i_row]
        km_v = float(te_d_sc[i_row, 0])
        flags = {
            "高齡_50歲以上": row["customer_age"] >= 50,
            "免費電子信箱": row["email_is_free"] == 1,
            "海外申請": row["foreign_request"] == 1,
            "無有效市話": row["phone_home_valid"] == 0,
            "無有效手機": row["phone_mobile_valid"] == 0,
            "低姓名信箱相似度": row["name_email_similarity"] < 0.25,
            "高短時申辦速度": row["velocity_6h"] >= apriori_quantiles["q_vel6"],
            "多組裝置信箱": row["device_distinct_emails_8w"] > 1,
            "前地址未填_負1": row["prev_address_months_count"] == -1,
            "高信用風險分": row["credit_risk_score"] >= apriori_quantiles["q_crs"],
            "KMeans高異常距離": km_v >= apriori_quantiles["q_km"],
            "高申請額度": row["proposed_credit_limit"] >= apriori_quantiles["q_lim"],
            "未持有他行卡": row["has_other_cards"] == 0,
        }
        return sum(
            1
            for r in top_apriori_rules
            if all(flags.get(p.strip(), False) for p in r["antecedent_str"].split("＋"))
        )

    picked = set()
    curated_rows = []

    def add_case(idx: int, case_id: str, title: str, desc: str):
        picked.add(idx)
        row_dict = test_raw_df.iloc[idx].to_dict()
        prob = float(s_te[idx])
        is_sen = row_dict["customer_age"] >= 50
        f3_thr = thr_f3_old if is_sen else thr_f3_young
        t_red = thresholds["triage_red_f3_old"] if is_sen else thresholds["triage_red_f3_young"]
        t_yel = thresholds["triage_yellow_f3_old"] if is_sen else thresholds["triage_yellow_f3_young"]
        triage_f3 = (
            "紅燈-即時攔截" if prob >= t_red else ("黃燈-OTP/KYC覆核" if prob >= t_yel else "綠燈-自動通過")
        )
        row_dict.update(
            {
                "case_id": case_id,
                "case_title": title,
                "scenario_description": desc,
                "expected_f1_flag": bool(prob >= thr_f1),
                "expected_f3_flag": bool(prob >= f3_thr),
                "expected_triage_f3": triage_f3,
                "true_fraud_bool": int(y_te[idx]),
            }
        )
        curated_rows.append(row_dict)

    # 1. CASE_01_SENIOR_RESCUED
    c1_cands = np.where(
        (y_te == 0) & (raw_test_age >= 50) & (s_te >= thr_f1) & (s_te < thr_f3_old)
    )[0]
    if len(c1_cands) > 0:
        mid_idx = int(c1_cands[np.argsort(s_te[c1_cands])[len(c1_cands) // 2]])
        add_case(
            mid_idx,
            "CASE_01_SENIOR_RESCUED",
            "高齡正常開戶被 F1 誤殺 → F3 平反通過",
            "Month 7 真實正常長輩申請案：傳統單一門檻 (F1) 因高齡代理特徵誤判為高風險，經 F3 分群校準後順利放行。",
        )

    # 2. CASE_02_FRAUD_RED_ALERT
    c2_cands = np.where(
        (y_te == 1) & (s_te >= max(thresholds["triage_red_f1"], thresholds["triage_red_f3_old"]))
    )[0]
    c2_pick = None
    if len(c2_cands) > 0:
        with_rules = [int(i) for i in c2_cands[:500] if count_rules_hit(int(i)) >= 1]
        c2_pick = with_rules[0] if with_rules else int(c2_cands[np.argmax(s_te[c2_cands])])
    if c2_pick is not None and c2_pick not in picked:
        add_case(
            c2_pick,
            "CASE_02_FRAUD_RED_ALERT",
            "典型高風險詐騙開戶 → 紅燈即時攔截",
            "Month 7 真實詐騙案：觸發多項白箱風險前兆規則，模型分數超過紅燈攔截線，雙策略皆即時阻斷。",
        )

    # 3. CASE_03_GRAY_ZONE_OTP
    t_yel_vec = np.where(test_old_mask, thresholds["triage_yellow_f3_old"], thresholds["triage_yellow_f3_young"])
    t_red_vec = np.where(test_old_mask, thresholds["triage_red_f3_old"], thresholds["triage_red_f3_young"])
    c3_cands = np.where((s_te >= t_yel_vec) & (s_te < t_red_vec))[0]
    c3_cands = [int(i) for i in c3_cands if int(i) not in picked]
    if c3_cands:
        add_case(
            c3_cands[len(c3_cands) // 2],
            "CASE_03_GRAY_ZONE_OTP",
            "灰區疑似申請案 → 黃燈 OTP / KYC 覆核",
            "Month 7 真實邊界案例：落於黃燈覆核區間，不直接封殺，改派發二次驗證 (OTP/KYC) 降低正常戶摩擦。",
        )

    # 4. CASE_04_YOUNG_LEGIT_PASS
    c4_cands = np.where((y_te == 0) & (raw_test_age < 50) & (s_te < 0.01))[0]
    c4_cands = [int(i) for i in c4_cands if int(i) not in picked]
    if c4_cands:
        add_case(
            c4_cands[0],
            "CASE_04_YOUNG_LEGIT_PASS",
            "低風險中青年正常開戶 → 綠燈秒速通過",
            "Month 7 真實低風險正常申請：風險極低，直接綠燈自動核准，兼顧使用者體驗。",
        )

    # 5. CASE_05_SENIOR_TRUE_FRAUD
    c5_cands = np.where((y_te == 1) & (raw_test_age >= 50) & (s_te >= thr_f3_old))[0]
    c5_cands = [int(i) for i in c5_cands if int(i) not in picked]
    if c5_cands:
        best_c5 = max(c5_cands[:200], key=lambda i: s_te[i])
        add_case(
            best_c5,
            "CASE_05_SENIOR_TRUE_FRAUD",
            "高齡真實詐騙案 → F3 仍精準攔獲",
            "證明 F3 提高高齡門檻是為「去除系統性誤殺」，面對真實高齡詐騙案仍能穩健攔截。",
        )

    # 6. CASE_06_YOUNG_FRAUD_F3_GAIN
    c6_cands = np.where(
        (y_te == 1) & (raw_test_age < 50) & (s_te >= thr_f3_young) & (s_te < thr_f1)
    )[0]
    c6_cands = [int(i) for i in c6_cands if int(i) not in picked]
    if c6_cands:
        add_case(
            c6_cands[0],
            "CASE_06_YOUNG_FRAUD_F3_GAIN",
            "中青年偽裝詐騙案 → F3 校準補捉成功",
            "Month 7 真實中青年詐騙案：在單一全域門檻 (F1) 漏網，經 F3 依族群校準門檻後成功補捉。",
        )

    cases_df = pd.DataFrame(curated_rows)
    cases_df.to_csv("sample_test_cases.csv", index=False, encoding="utf-8-sig")

    bundle = {
        "sklearn_version": sklearn.__version__,
        "seed": SEED,
        "best_k": best_k,
        "raw_input_columns": raw_input_columns,
        "zero_var_dropped": zero_var_train,
        "preprocessor": preprocessor,
        "kmeans": final_km,
        "dist_scaler": dist_scaler,
        "model": hgb_clf,
        "thresholds": thresholds,
        "apriori_quantiles": apriori_quantiles,
        "top_apriori_rules": top_apriori_rules,
        "default_record": default_record,
    }
    joblib.dump(bundle, "baf_model_bundle.joblib", compress=3)

    with zipfile.ZipFile("baf_inference_bundle.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write("baf_model_bundle.joblib")
        zf.write("sample_test_cases.csv")

    b_mb = os.path.getsize("baf_model_bundle.joblib") / (1024 * 1024)
    z_mb = os.path.getsize("baf_inference_bundle.zip") / (1024 * 1024)
    print(f"\n完成！總耗時 {time.time() - t_start:.1f}s")
    print(f" - baf_model_bundle.joblib : {b_mb:.2f} MB")
    print(f" - sample_test_cases.csv   : {len(cases_df)} 筆測試案例")
    print(f" - baf_inference_bundle.zip: {z_mb:.2f} MB")

    try:
        from google.colab import files

        files.download("baf_inference_bundle.zip")
        print("已觸發 Colab 自動下載 baf_inference_bundle.zip！")
    except ImportError:
        print("非 Colab 環境，請至當前目錄取得 baf_inference_bundle.zip。")


if __name__ == "__main__":
    main()
