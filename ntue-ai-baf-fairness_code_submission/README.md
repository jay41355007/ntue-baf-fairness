# 打詐不誤殺：金融開戶多階段風險分流與演算法公平性審計系統

> 國立臺北教育大學 AI 競賽｜**AI 程式設計組**參賽作品

---

## 演算法與模型核心說明（3–5 句精華版）

本系統針對 NeurIPS 2022 線上金融開戶詐騙資料集（`Base.csv` 與 `Variant II.csv`，共 200 萬筆紀錄），設計了一套四階段無統計污染的時序風險分流與公平性審計管線。首先在 Stage 0 偵測並修正隱性缺值哨兵碼（`-1` 與負額餘額，同時保留合法負值信用分與速率特徵），並嚴格依月份時序切分訓練（Month 0–5）、驗證（Month 6）與盲測（Month 7）以避免未來資訊洩漏；接著於 Stage 1 僅使用訓練集正常開戶樣本建立 K-Means（$K=5$）行為群心並輸出異常距離特徵，串聯送入 Stage 2 梯度提升樹（HistGBM）與其他四類模型在銀行實務標準 $\text{FPR} \le 5\%$ 下進行盲測評比與三層風險分流。最後在 Stage 3–4 透過 Permutation Importance 與 Apriori 關聯規則提供防詐白箱解釋，並實證單純刪除年齡欄位仍會因代理變數（Proxy Bias）誤殺高齡正常戶，進而提出驗證集分群獨立門檻校準（F3）在不犧牲整體抓詐能力的前提下將 $\ge 50$ 歲高齡族群誤殺率由 10.81% 降至 4.82%（預測均等比率由 0.3324 提升至 0.9681）。

---

## 本人原創貢獻與人機協作亮點

* **本人主導設計與驗證**：
  1. 領域防污染策略設計：辨識資料集表面零缺失下的 `-1` 假乾淨陷阱（未處理前平均數失真最高達 $-76.32\%$），同時區分並保留 `credit_risk_score` 與 `velocity_*` 的合法負值。
  2. 演算法公平性審計與代理變數實證：比較標準模型（F1）、天真刪年齡（F2）與分群門檻校準（F3），並於極端盛行率偏見資料集 `Variant II.csv` 完成壓力測試（PE Ratio 達 0.9912）。
  3. 實務三層風險分流與白箱規則庫：串聯 K-Means 異常距離、HistGBM 機率分流（綠燈放行／黃燈 OTP 覆核／紅燈即時攔截）與 Apriori 高提升度複合規則（最高 Lift 達 6.14）。
* **人機協作亮點**：
  * 透過 AI 輔助快速完成五大模型橫向比較腳本、Streamlit 單頁互動審計網頁重構，以及單元測試與 CLI 一鍵驗證工具，使研究型 Notebook 升級為評審可在 10 秒內啟動驗收的確定性產品系統。

---

## 10 秒鐘快速啟動與驗收指南

### 1. 建立環境並安裝套件
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. （若尚未匯出模型檔）3 分鐘產出推論模型包
評審與使用者無需重跑 200 萬筆五大模型完整訓練。若 `artifacts/baf_model_bundle.joblib` 尚未存在：
1. 將 [`colab/export_inference_bundle.ipynb`](colab/export_inference_bundle.ipynb) 上傳至 Google Colab 並全部執行（約 2～3 分鐘，使用匿名模式自動下載 `Base.csv`）。
2. 下載自動匯出的 `baf_inference_bundle.zip` 並解壓縮。
3. 將 `baf_model_bundle.joblib` 與 `sample_test_cases.csv` 放入本專案 `artifacts/` 目錄。

### 3. 一鍵 CLI 驗證真實 Month 7 盲測案例
```powershell
python verify_cases.py
```
此指令會讀取 `artifacts/sample_test_cases.csv` 中的 6 筆真實盲測個案（包含「高齡正常開戶被 F1 誤殺、經 F3 平反通過」代表個案），逐筆核對「輸入 → 預期結果 → 實際結果」並輸出 `PASS / FAIL`。

### 4. 啟動互動式 Web Demo
```powershell
streamlit run app.py
```
瀏覽器開啟後即可：
* **切換 F1 傳統單一門檻 vs. F3 分群公平門檻**：親眼驗證高齡長輩從被誤殺變成放行。
* **檢視 Apriori 白箱解釋與 Stage 0 隱性缺值攔截**。
* **瀏覽 `Base.csv` 與 `Variant II.csv` 完整 200 萬筆實測數據與 10 張圖表**。

---

## 專案目錄結構

```text
ntue-ai-baf-fairness/
├── app.py                        # Streamlit 單頁互動風險分流與公平性審計系統
├── verify_cases.py               # CLI 一鍵可查驗測試基準驗收腳本
├── requirements.txt              # 鎖定 scikit-learn==1.6.1 確保跨平台模型相容
├── src/
│   ├── features.py               # Stage 0 隱性缺值清洗與 Stage 1 K-Means 特徵萃取
│   ├── rules.py                  # Stage 3 語意風險指標與 Apriori 白箱規則評估
│   └── inference.py              # 確定性推論引擎 (BAFInferenceEngine)
├── colab/
│   ├── export_inference_bundle.ipynb  # 3 分鐘 Colab 輕量模型與案例匯出 Notebook
│   └── export_inference_bundle.py     # 同等價 Python 腳本版
├── notebooks/
│   └── BAF_Fraud_Fairness_Full_Experiment.ipynb  # 完整四階段雙資料集實驗備查檔
├── assets/
│   ├── results_summary.json      # 200 萬筆實測結構化指標
│   └── figures/                  # 10 張高解析度實驗視覺化圖表
├── artifacts/                    # 放置匯出後的 joblib 模型與 sample_test_cases.csv
└── tests/
    └── test_pipeline.py          # 單元測試與資安/隱私掃描
```

---

## Streamlit Community Cloud 免費部署指南（5 分鐘取得線上 Demo 網址）

本專案推論模型檔 `artifacts/baf_model_bundle.joblib` 僅約 **0.36 MB**（無需 Git LFS）、且完全離線不需任何外部 API Key，可直接部署為公開線上 Demo 供評審免安裝試玩：

1. 將整個 `ntue-ai-baf-fairness/` 資料夾推送至公開 GitHub Repository（`.gitignore` 已自動排除 `.venv/` 與暫存檔，並保留 `artifacts/baf_model_bundle.joblib` 與 `artifacts/sample_test_cases.csv`）。
2. 前往 [share.streamlit.io](https://share.streamlit.io) 以 GitHub 登入並點選 **Create app**。
3. 選擇該 Repository，將 Main file path 設為 `app.py`（Advanced settings 選擇 Python 3.11，系統會自動依 `requirements.txt` 安裝 `scikit-learn==1.6.1` 與相依套件）。
4. 點選 **Deploy!** 約 1～2 分鐘即可取得公開線上 Demo 網址，可直接填入競賽報名表單。

---

## 資安與競賽合規聲明

* 本專案全部推論皆採**本地離線確定性模型**，**不包含**任何 API Key、Kaggle Token、密碼或未授權個人資料。
* 資料來源為公開學術基準資料集 NeurIPS 2022 *Bank Account Fraud (BAF) Dataset Suite*（`sgpjesus/bank-account-fraud-dataset-neurips-2022`）。
