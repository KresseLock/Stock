# 🇹🇼 台灣股市量化交易系統
### Taiwan Stock Quantitative Trading System

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/LightGBM-ML_Engine-2ecc71?style=for-the-badge&logo=leaflet&logoColor=white"/>
  <img src="https://img.shields.io/badge/Optuna-Hyperparameter_Search-FF6F00?style=for-the-badge"/>
</p>

<p align="center">
  一條龍全自動化台股量化預測系統 · LightGBM 多天期分類預測 · Optuna 貝葉斯調參 · Out-of-Sample 實戰回測
</p>

---

## ⚡ 日常操作速查

> 不熟系統架構也能用。找到你的情境，照著跑就對了。

### 🗓️ 每天 / 每週 / 定期要做什麼

| 頻率 | 做什麼 | 指令 |
| :--- | :--- | :--- |
| **每天** 收盤後（約 15:40） | 下載資料 → 重建特徵 → 產生明日掛單建議 → 備份（**不重訓模型**，見下方說明） | `python Auto_RUN.py` |
| **每週** | 實驗巡檢：重算特徵/模型/模擬出報告（跳過 Optuna）。**不會更換生產模型與參數**，看完報告再決定 | `python run_workflow_experiment.py --skip_optuna` |

> **為何每天不重訓**：模型的訓練資料被 `BACKTEST_DATE` 截斷而固定，每天重訓學不到新資料；反而會因為補抓到舊資料、`Stocks.txt` 持倉變動、產業表更新，悄悄換成一個沒驗證過的模型。要換模型請手動 `python auto_pipeline.py -s train`，並先走把關（見 `.claude/CLAUDE.md` §4.5 #9）。
>
> **`Auto_RUN.py` 與 `run_workflow_experiment.py` 不可同時執行**：實驗流程會在執行中改寫 `config.py`、切換模型，兩者共用同一把執行鎖，後啟動的會直接中止並印出正在執行的是誰。
| **每季**（3 個月） | 跳過因子調參，重跑含風控調參的全流程 | `python run_workflow_experiment.py --skip_factor_opt --fresh` |
| **每年 / 重大事件後** | 完整重訓（含重新搜尋最佳技術指標） | `python run_workflow_experiment.py --fresh` |

---

### 📡 每天跑完 Auto_RUN.py 後，看 inference 輸出的這一行

```
[市況過濾器] regime=Bull | 買入門檻=5.0% | 動能混合: ✅ 啟用 (連續第 3 天)
```

| 動能混合顯示 | 意思 | 系統行為 |
| :--- | :--- | :--- |
| `✅ 啟用` | 牛市確認，動能排序開啟 | 選股 = 30% 模型分 + 70% 相對強度 |
| `⏳ 確認中 (N/3 天)` | 剛進牛市，等待確認 | 純模型分排序，保守選股 |
| `❌ 關閉` | 非牛市 | 純模型分排序，門檻自動提高 |

明日掛單建議在 `predictions/prediction_<日期>.txt`。

---

### 🔬 想重新搜尋更好的技術指標因子

**前提**：確認 `config.py` 中 `BACKTEST_DATE = "20250801"`（模式 A）

```powershell
python auto_pipeline.py -s o   # 搜尋最佳指標參數（可從上次結果暖啟動）
python auto_pipeline.py -s f   # 用新因子重建特徵
python auto_pipeline.py -s t   # 重訓模型
python trading_sim.py --start 2025-08-02 --end 2026-06-18 -c 2000000  # OOS 驗證
```

**判斷結果**：

| OOS 結果 vs 當前基準（自行回測取得） | 決策 |
| :--- | :--- |
| 報酬更高 且 MDD 沒有明顯惡化 | 保留新 `configs/best_factors.json` |
| 沒有改善 或 MDD 更大 | 還原舊 `best_factors.json`，維持現狀 |

> 💡 **自動備份與還原**：在執行因子最佳化 `python auto_pipeline.py -s o` 前，系統會自動將舊的 `best_factors.json` 備份為 `best_factors.json.bak`。若需還原舊設定，請依您的終端機類型執行對應指令：
>   * **PowerShell**: `Copy-Item configs/best_factors.json.bak configs/best_factors.json`
>   * **CMD**: `copy configs\best_factors.json.bak configs\best_factors.json /y`
>   * ⚠️ **重要提醒**：覆蓋還原 `best_factors.json` 後，**必須重新執行以下指令**以重製硬碟上的特徵矩陣與模型檔：
>     ```powershell
>     python auto_pipeline.py -s f   # 用舊因子重新計算並覆寫特徵
>     python auto_pipeline.py -s t   # 用舊特徵重新訓練並覆寫模型
>     ```
>     若不重新執行，系統磁碟中的特徵矩陣（`features_combined.parquet`）與模型仍會維持新（較差）因子的狀態，導致還原失敗。

> ⚠️ `Auto_RUN.py` 每天自動跑的因子優化（模式 B）評估窗口含近期牛市，分數天然偏高，**不能拿來跟上面的 OOS 數字比較**。

---

### 🚨 週報（analyze_regime_stability.py）看到這些要注意

| 指標 | 警告門檻 | 動作 |
| :--- | :--- | :--- |
| 60日滾動 RankIC | < 0.020 且連續下滑 | 🟡 加強監控，下週再確認 |
| OOS RankIC | < 0.015 | 🟡 加強監控 |
| PSI（特徵漂移） | > 0.25 | 🟡 加強監控 |
| OOS RankIC | < 0（連續兩週） | 🔴 本週內跑 `run_workflow_experiment.py --skip_factor_opt --fresh` |
| Mode A OOS 回測報酬 | < 0% | 🔴 本週內跑完整重訓 `run_workflow_experiment.py --fresh` |
| Stage C 下界報酬 | < -5% | ⛔ 立即暫停實倉，等重訓完再說 |

---

### 🔁 重訓完後必做兩件事

> ⚠️ **不要無腦部署 mode_b**——`run_workflow_experiment.py` 打開報告 [reports/workflow_experiment_report.md](reports/workflow_experiment_report.md)，先看「⚖️ 候選 (mode_b) vs 現行 (incumbent) 潔淨 OOS 回測比較」章節結尾的結論句。這是同模型、同（乾淨 OOS）區間下，本輪候選參數與目前部署參數的直接對決，**唯一目的就是防止把一組更差的參數部署上去**（已有實際案例：某輪候選在潔淨 OOS 明顯輸給現行參數，若無腦部署等於自砍報酬）。結論句的判準是**報酬與回撤雙贏**，只贏報酬不算。
>
> 該節的 OOS 視窗只對「模型」乾淨，對「風控參數」不乾淨（候選與現行的調參區間都涵蓋它），所以它比的是「兩組都看過這段資料時誰表現好」。想要參數層級的乾淨對照，另外跑零參數的 `python scripts/validate_candidate_params.py`，細節見文末「已知限制與下一步」一節。

```powershell
# 1. 只有報告結論寫「建議部署」才執行；寫「不建議部署」就跳過，維持現行 best_trading_params.json 不動
Copy-Item configs\best_trading_params_mode_b.json configs\best_trading_params.json -Force

# 2. 驗證 Stage C 下界仍 > 0%（跑不到正報酬就別投真錢，先 paper trading）
python trading_sim.py --start 2025-08-02 --end 2026-06-18 -c 2000000
```

---

### 📊 系統績效

> **為什麼這份文件看不到報酬率數字？** 策略還在持續調整，短期回測的獲利數字參考價值很低，而且很容易被誤會成「實盤就會賺這麼多」。所以整份文件都不放績效數字——想知道目前表現，請自己跑一次回測：
>
> ```powershell
> python trading_sim.py --start <起> --end <迄> -c <資金>
> ```
>
> 看數字時也請記得它的限制：用單一最終模型一次跑完整段，會帶一點點「偷看過未來」的優勢；想得到比較乾淨的前瞻預期，要改走 `run_workflow_experiment.py` 的雙模型 bracket 驗證。
>
> 模型目前用 86 個特徵（含 `beta_60d`、`pct_from_52w_high`），訓練資料截止到 2025-08-01。

---

## 🎯 系統核心特色

> 一般的「相對選股」模型有個老毛病：就算遇到大盤崩盤，它還是會滿倉買進——只是去挑「跌得最少」的股票，結果資產還是跟著大盤一起往下沉。本系統用底下這幾層防禦機制，把這個問題解掉。

### 絕對收益多層防禦架構

| 層級 | 機制 | 說明 |
|------|------|------|
| **第一層** 宏觀感知 | 辨識市場多空環境 | 注入全市場日報酬均值、市場寬度（上漲比例）與板塊趨勢強度 |
| **第二層** 混合型標籤 | 強勢股雙重門檻 | 強勢股需同時滿足：相對排名前 20% **且** 絕對報酬率 > 0%，崩盤日不產生買入標籤 |
| **第三層** 智慧空倉 | 全面信號惡化自動避險 | Day1 分數全面下滑時，系統自動判定無股可買，100% 空倉持現金 |
| **第四層** 市況過濾器 | 趨勢市進攻、震盪市防守 | 依昨日大盤趨勢 (10日均報酬) 動態切換買入門檻：多頭低門檻積極進場、震盪盤整高門檻防守、空頭實質空倉。解決靜態門檻「多頭少賺、震盪爆倉」的兩難 |

### 多源數據融合

| 數據來源 | 內容 |
|---------|------|
| 📊 **TWSE 證交所** | 收盤行情、三大法人買賣超、融資融券、個股與大盤本益比、殖利率 |
| 📈 **TAIFEX 期交所** | 台指期外資未平倉淨額 |
| 🏦 **TDCC 集保所** | 每週大戶持股分級比例 |
| 📋 **FinMind** | 月營收、季報（損益表、資產負債表、現金流量表）、歷年股利 |

---

## 🔄 系統工作流程

```mermaid
flowchart LR
    A["🕷️ 數據爬蟲\nscraper.py"] --> B["⚙️ 貝葉斯因子調參\noptimize_factors.py"]
    B -->|configs/best_factors.json| C["🔬 特徵工程重建\nfeature_engineering.py"]
    C -->|.parquet| D["🤖 模型訓練\ntrain.py"]
    D --> E["📡 推理預測\ninference.py"]
    E -->|多空分數| F["📊 交易模擬回測\ntrading_sim.py"]
```

---

## ✨ 功能模組詳解

<details>
<summary><b>🕷️ 多源容錯爬蟲 (scripts/scraper.py)</b></summary>

- 整合原 `main.py`、`patch_finmind.py`、`fetch_categories.py`、`check_data.py` 入口。
- 免 Token 抓取證交所收盤行情、三大法人買賣超、融資融券、借券餘額、當沖比例、外資持股、本益比、殖利率。
- 期交所台指期外資未平倉、集保所每週大戶持股。
- 整合 FinMind 月營收與三大財務報表（支援 `FINMIND_CACHE_DAYS` 自訂天數快取，預設 15 天，可由 `config.py` 自由調校）。
- 具備失敗計數略過（`failed_dates.json`）與空值快取機制，節省 Token 與網路開銷。
- **限額智慧控制**：遭遇 API 429/402 限制時，若為全流程執行（Auto_RUN）會拋出 `FinMindLimitExceeded` 並自動跳過爬蟲不卡死流程；若為單獨執行下載（`-s d`），主控會自動改為「原地等待 1 小時重置」以確保資料抓完。
- **資料庫完整性校驗 (`-c` / `--check`)**：整合極端價格與幽靈資料校驗。引進 `GHOST_DATA_PCT_THRESHOLD`（在 `config.py` 定義，預設 15%）作為價格跳空門檻，並對「歷史最後一天」加入保護機制，避免因股票分割（例如 2025 年 0050 的 1 拆 4）、大型除權息或減資造成的正常價格跳空而被判定為異常，防範骨牌效應導致歷史資料被連續刪除。

</details>

<details>
<summary><b>⚙️ 精密特徵工程 (scripts/feature_engineering.py)</b></summary>

- **技術指標**：Moving Average (MA)、KD、RSI、MACD、布林通道 (Boll)、ATR、成交量比 (Vol MA)（指標參數均可由 Optuna 最佳化）。
- **多週期動能特徵**：`ret{w}`（多週期報酬率）、`RS_{w}d`（個股相對大盤強弱）、`up_days_5`（5日上漲天數），週期由 `config.py` 的 `MOMENTUM_WINDOWS` 控制（預設 `[3, 10, 20]`）。修改週期後需重跑 `auto_pipeline.py -s f` 重建特徵。
- **市場敏感度特徵**（2026-06-20 新增，84→**86 特徵**）：`beta_60d`（60 日滾動 Beta vs 大盤，Beta>1=高敏感動能股、Beta<1=防禦股，clip ±5）、`pct_from_52w_high`（距 52 週高點距離，接近高點 = 強動能確認）。重訓後選股更精準抓高 Beta 動能股，對大盤走強的敏感度大幅提升。
- **法人籌碼**：外資/投信/自營買賣超、連續買超天數、滾動累積籌碼。
- **市場感知**：全市場日報酬均值、市場寬度（上漲比例）5日/20日滾動趨勢。
- **板塊強度**：依 `scripts/stock_categories.json` 計算各產業每日平均報酬與滾動強度。
- **自動消除 Level Bias**：絕對金額轉為比例/變化率，避免模型記住個股身份。

</details>

<details>
<summary><b>🔬 貝葉斯超參數最佳化 (scripts/optimize_factors.py)</b></summary>

- 使用 Optuna TPE 框架自動搜尋技術指標最佳參數組合。
- 嚴格日期分界防止前視偏差（Lookahead Bias）。
- 支援 Early Stopping（連續 N 輪無進展自動終止）。
- 結果存至 `configs/best_factors.json`，供後續流水線復用。

</details>

<details>
<summary><b>🤖 智能推論預測 (scripts/inference.py)</b></summary>

- 讀取最新一天資料，載入 LightGBM 模型推論未來 1~3 天多空分數。
- 自動對齊持倉清單，計算即時浮動損益（需在 `Stocks.txt` 填入成本）。
- 依交易模擬器策略參數自動輸出明日建議買進 / 賣出掛單。
- **ATR 動態停損與 `trading_sim.py` 對齊**（2026-06-25）：持倉賣出判定改用與回測同一套 ATR 動態停損（`compute_stop_pct`，`-1.5 × atr18_pct` 夾 -5%~-15%），不再用固定 -8%。每檔買進建議直接印出「ATR停損 <價>[<%>]」（依個股波動逐檔不同），成交後填入 `Stocks.txt` 第 4 欄（格式 D）即以買入日鎖定價精確判停損，未填則退回當日 ATR 近似。
- **智慧限價掛單**：自動依預測信心強度動態推薦溢價幅度（+1.5% ~ +2.5%），並對齊台灣股市報價升降單位 (Tick Size) 四捨五入，直接輸出開盤建議掛單限價，省去人工計算。
- **即時市況狀態顯示**：每次推理結束後印出目前 regime（Bull/Sideways/Bear）、有效買入門檻，以及動能混合排序狀態（`✅ 啟用` / `⏳ 確認中 N/3 天` / `❌ 關閉`），讓使用者一眼掌握今日選股邏輯。
- 自動排除 ETF，優先顯示「可立即行動」的高分標的。

</details>

<details>
<summary><b>📊 實戰交易模擬器 (trading_sim.py)</b></summary>

- 模擬真實手續費（0.1425%）與證交稅（0.3%）；報表逐筆拆出「手續費／證交稅」欄位，結算另印「交易成本總覽」（買賣回合數、總手續費、總證交稅、成本佔期初資金比、成本侵蝕毛利比），用以診斷是否進出過頻、利潤被費用／稅吃掉。手續費率定義於 [config.py](config.py) `FEE_RATE`（未來調降只改該處）。
- **ATR 動態停損**（預設啟用）或固定停損（-8% fallback）+ 信號轉弱出場雙重保護。
- **Bull regime 動能混合排序**（2026-06-20 新增）：Bull 市場下，選股順序 = 0.30 × 模型 D1 分數 + 0.70 × RS_20d 百分位排名；閾值過濾仍用原始模型分數，不改變風控邏輯。搭配 **Hysteresis 計數器**（`MOMENTUM_BULL_CONFIRM_DAYS=3`）：需連續 3 天 Bull 才啟用，任何非 Bull 天立即重置，防止熊牛轉換振盪期誤觸。
- **曝險率報告**：回測結束自動輸出各市況（Bull/Sideways/Bear）的平均持倉格位與滿倉率，驗證 Bull 期間資金充分部署。
- 剩餘現金動態配倉（不固定每檔金額，依剩餘槽位均分）。
- **動態參數覆蓋**：支援透過 CLI 參數覆蓋大盤避險紅燈與停損門檻，以便於回測探索。
- **真實 T+2 交割機制模擬**：細分「購買力（可用資金）」與「銀行實質餘額（T+2 扣/入款）」，賣出股票當天資金可立即滾動買入，但實質款項於兩日後才完成交割。
- **以「張」(1000 股) 為交易單位**（台股實況）：買進股數無條件捨去到整張，由 [config.py](config.py) `LOT_SIZE` 定義。`ODD_LOT_ENABLED`（預設 `False`）開啟時，只有連 1 張都買不起的高價股，才會退而求其次去買零股、成交價抓收盤的「最後揭示賣價」（吃賣單）；實測在這段區間，純買整張的表現比夾零股還好，所以預設就純整張。回測結束會輸出多分頁 Excel 報表。

</details>

<details>
<summary><b>🤖 LightGBM 多天期分類模型訓練器 (scripts/train.py)</b></summary>

- 訓練三個獨立的 LightGBM 分類模型，分別預測未來 1、2、3 天的強勢/弱勢/中性標籤。
- **樣本大跌懲罰機制 (Loss Weighting)**：自動計算未來 3 天內最低收益率。若低於跌幅門檻 [SAMPLE_WEIGHT_DROP_THRESHOLD](config.py) (預設 -5%)，將該樣本權重乘以 [SAMPLE_WEIGHT_PENALTY](config.py) (預設 2.0)。這能強制模型在學習過程中優先避開具有大跌風險的個股，從而在選股層面有效抑制模擬交易與實盤中的最大回撤 (MDD)。
- **時間衰減樣本加權**：近期樣本獲較高訓練權重（`DEFAULT_DECAY_LAMBDA=0.002`，半衰期約一年），使模型更快響應近期市況轉變。設為 `0` 可停用衰減。
- **IC 反轉因子排除**：`EXCLUDE_FEATURES`（`config.py § 7`）列出的欄位會在訓練前移除，防止 OOS 方向反轉的因子污染模型排序能力。
- 採用嚴格的時間序列資料劃分 (70% 訓練, 10% 驗證, 20% 測試) 防止過擬合與數據洩漏。

</details>

<details>
<summary><b>🩺 訊號與市況穩定性診斷分析器 (scripts/analyze_regime_stability.py)</b></summary>

- 計算樣本內 (IS) 與樣本外 (OOS) 的選股相關指標，包括 RankIC、選股單調性 (Monotonicity) 以及首名組別的超額 Alpha 收益。
- **特徵漂移監控**：計算特徵的 Population Stability Index (PSI)，評估特徵分佈隨市場暴漲或狀態改變的漂移程度 (若 PSI >= 0.25 且 RankIC 顯著衰退，代表因子已失效)。
- 按市況分層輸出 (Bear / Bull / All) 指標，作為是否需要回到模式 A 重新篩選或設計因子的依據。

</details>

<details>
<summary><b>🎛️ 交易策略與避險參數自動調參器 (scripts/optimize_trading_params.py)</b></summary>

- 使用 Optuna TPE 貝葉斯演算法搜尋模擬交易風控參數（大盤避險門檻 `panic_ma5`／`panic_breadth`、掛單溢價 `markup_pct`；加 `--regime` 則搜尋市況動態買入門檻與各市況持股檔數上限，取代靜態 `buy_threshold`）。
- **Regime-Robust 加權評分**：把回測期間依大盤實際走勢自動切成 Bull／Sideways／Bear 三段，各段分別計算 Alpha、多空 Spread、Calmar 比率並依權重加總（權重見 `config.py § 2.4`），再依 √天數正規化平均——避免樣本數過少的市況段主導分數。全期最大回撤超過 `MDD_TOLERANCE` 時另扣分，防止「段內漂亮、跨段爆倉」的角落解。
- **執行記錄自動落檔**：全程 tee 到 `reports/optimize_trading_params_<時間戳>.log`（utf-8），主控台同時即時顯示進度（每窗每 `WF_PROGRESS_EVERY` 輪一行心跳）。**不要自己加 `>` 重導向**——那會讓主控台整段空白，還得另開視窗 tail。`scripts/validate_candidate_params.py` 同樣內建，落檔到 `reports/validate_candidate_params_<時間戳>.log`。
- **調參區間**：起訖日預設讀取 `config.py § 10.5` 的 `TRADING_OPT_START_DATE`／`TRADING_OPT_END_DATE`（預設 `2022-01-02 ~ 2025-12-31`，含 2022 完整熊市壓力樣本，終點刻意留白供裁判驗證），可用 `-s`/`-e` 覆寫。
- **候選向量評分守門（`-wf` 模式）**：Walk-Forward 逐維取各窗最佳值的中位數，會拼出「沒有任何窗口驗證過」的組合——某窗選的寬鬆 Bull 判定，可能跟另一窗選的曝險設定焊在一起。故在寫檔前把所有可交付向量（中位數、各窗最佳、以及「保守中位數」＝不穩定維度沿用現行部署值）放到**同一個區間**上各回測一次，取**部署判準**下最好的一組寫出，並把各向量的得分／報酬／回撤記進 `walk_forward_vector_scores`。`best_score`／`overall_metrics` 記錄真實績效（舊版硬寫 0.0，等於候選從未被評分）。
- **排序區間＝整段調參區間（尾端 holdout 已停用）**：`config.py` 的 `WF_HOLDOUT_RATIO` 預設 `0.0`。曾試過把調參區間尾端切一段 holdout（四窗都不許看）在其上排序，以消除「向量在自己訓練期上分數高」的 in-sample 選美，但 **2026-08-31 實測否決**：換排序區間對「選誰」零作用（部署判準在兩個區間選出同一向量），而切 holdout 讓四窗少看最近 9.5 個月，整池的裁判區表現系統性退化，淨效果是純虧。數字見 [scripts/EXPERIMENTS_PENDING.md](scripts/EXPERIMENTS_PENDING.md)「已結案實驗：尾端 holdout 選向量」。機制保留在程式裡（設 `WF_HOLDOUT_RATIO > 0` 即啟用；區間太短則自動退回並警示），日後若要試非尾端／輪替式 holdout 可直接復用。排序區間與該區間績效記在候選檔的 `walk_forward_score_range`／`walk_forward_holdout`，`overall_metrics` 則固定是 `date_range` 全段，兩者不混用。
- **排序依據＝部署判準，不是 Optuna 目標函式得分**（`config.py` 的 `WF_SELECT_RULE`，預設 `"deploy_gate"`）：先取 **Pareto 前緣**（沒有別的向量在報酬與回撤上同時勝過它），再於前緣內取 **Calmar 最高**者。動機：目標函式與部署判準是兩把不同的尺，實測會選到被雙面支配的向量（報酬與回撤同時輸給另一組）。前緣之所以要當硬門檻而不是只排 Calmar，是因為報酬為負時 `ret/mdd` 會**獎勵更大的回撤**，而排序區間上多數向量報酬為負是常態。**目標函式沒有被廢掉**——它仍照常驅動每個窗口內的 Optuna 搜尋，只是不再決定最後交付哪一組；兩把尺的分歧會印在 log 並記進 `walk_forward_selection`。設 `WF_SELECT_RULE = "objective"` 可退回舊行為做回溯對照。
- **穩定度分級**：以變異係數 CV 分「穩定／需注意／不穩定」，門檻見 `config.py` 的 `WF_STABILITY_CV_WARN`／`WF_STABILITY_CV_BAD`。判為不穩定的維度，其窗口間中位數等於取在雜訊上，故另組一個「保守中位數」候選進場競爭，而非靜默覆蓋（靜默覆蓋只會再造出一個沒被驗證過的混搭向量）。
- **搜尋空間只放「真的會生效」的維度**：`regime_bear_pos` 已移出——Bear 買入門檻固定 `99.0`（實質空倉不進場），而檔數上限只用於擋新進場，該維度沒有任何生效路徑，留著只會空耗搜尋預算並在穩定度報表產生假數字；部署時由 `config.REGIME_MAX_POSITIONS["Bear"]` 提供固定值。
- **裁判區污染警示**：調參終點越過 `TRADING_OPT_END_DATE` 時會印警示，說明本輪參數已看過那段資料、該段不可再用於驗證它，並算出新的乾淨裁判區起點。**只警示不阻擋**——`run_workflow_experiment.py` 模式 B 設計上就以「最新資料日 + `--deploy`」產出實盤參數（實盤部署本來就該用全部可得資料），擋下會打死整條流水線。
- **候選檔機制**：預設結果寫入 `configs/best_trading_params_candidate.json`（不影響部署），須先跑 `scripts/validate_candidate_params.py` 體檢通過，才手動複製為 `best_trading_params.json`，或加 `--deploy` 直接覆寫部署檔。

</details>

<details>
<summary><b>🩹 候選風控參數體檢器 (scripts/validate_candidate_params.py)</b></summary>

- **零參數執行**：`python scripts/validate_candidate_params.py`，不需要記任何旗標（只有可選的 `-c` 改資金）。三件事它自己決定：
  - **裁判區**＝候選調參終點的次一交易日 ~ 資料最新交易日（交易日曆直接讀特徵檔，不寫死日期）。
  - **對照組**＝現行部署檔；若現行部署檔的調參區間也涵蓋裁判區，會**自動換掉它**並印出理由——拿看過裁判區的參數當對照會系統性偏袒它，任何守紀律的候選都不可能贏。替代對照取 `configs/` 裡調參終點最晚、且早於裁判區起點的參數檔。
  - **9 條路徑**＝起點各往後挪 0~16 個交易日、**終點固定**。
- **為何是「挪起點」不是「切段」**：本策略最少持有天數 11~23 天且獲利靠肥尾，把區間切小段（尤其按月）會月初空手重建倉、月底截斷跨段贏家，系統性低估績效。評估一律用連續長區間。
- **為何要 9 條**：單路徑差值可能被單筆極端交易主宰，同一策略換起點的報酬漂移幅度極大，故以中位數為準。輸出會印出逐路徑數字與報酬贏／回撤贏／雙贏三個計數，看得到離散度——只看彙總數字容易把雜訊擬合成「高原」。
- **判準**：報酬與回撤**中位數雙贏**，且過半路徑雙贏，才算勝出。不接受「拉高回撤換報酬」。
- **不會自動部署**：執行期間會暫時替換 `configs/best_trading_params.json`，結束時（含中途例外／Ctrl+C）一律從備份還原；要不要採用候選由使用者自行決定。

</details>

<details>
<summary><b>🔬 參數敏感度自動診斷器 (scripts/param_sensitivity.py)</b></summary>

- 與 `optimize_trading_params.py` **互補**：優化器負責「**找**」最佳參數（Optuna 黑箱），本工具負責「**解釋**」參數——透明呈現每個風控參數如何牽動報酬／回撤／資金曝險／對大盤的超額擷取，讓你看著數據手動決策，而非盲信優化器的單一結果。
- **單因子掃描 (OFAT)**：以 `configs/best_trading_params.json` 為基準，每次只掃描一個參數（其餘固定），跨「震盪市 / 大多頭」兩段相反市況回測。
- **三大歸因指標**（從回測 history 反推）：大盤 Benchmark(beta)、平均曝險率（量化資金利用率）、Capture（策略報酬 / 大盤報酬，>1 表勝過 beta 有 alpha）；另附 **OptScore = Return − 2×MDD**，直接重現優化器評分邏輯，一眼看穿「為何優化器選了不交易」。
- **執行摘要 (Executive Summary)**：報告開頭自動彙整成可直接照做的決策清單——✅ 跨市況穩健可直接改、⚠ 跨市況不穩定勿設靜態值、⊘ 現行基準下惰性建議值不可信、🎚️ 曝險旋鈕、🔴 資金利用率警示。
- **數據存檔與秒級重生**：原始數據另存 `reports/param_sensitivity_report_data.json`，可用 `--from-json` 不重跑回測、秒級重新產生報告。
- 輸出 `reports/param_sensitivity_report.md`。執行：`python scripts/param_sensitivity.py`（3 個高影響參數）、`--full`（全部 6 個）、`-p A,B`（指定參數，逗號多選）、`--from-json`（秒級重生）、`--base buy_threshold=5`（覆寫基準重測惰性參數）。

</details>

<details>
<summary><b>📅 時光機樣本外單日回測器 (scripts/backtest.py)</b></summary>

- 針對單一基準日期 (D) 的走步驗證 (Walk-forward Validation) 工具。它會將時間軸限制在日期 D 之前，自動訓練 Day 1 ~ Day 3 的 LightGBM 模型，並在 D 之後的 3 個交易日上執行預測，輸出真實命中率。
- 自動加載 [Stocks.txt](Stocks.txt) 自選股進行對比，印出其多空分數、預測漲跌與實際漲跌。

</details>

---

## 📁 目錄結構

<details>
<summary>展開查看完整目錄結構</summary>

```text
Stock/
├── 📂 data/                    # 原始 CSV、快取 JSON、特徵 Parquet
│   ├── 📂 raw_price/           # 每日收盤行情與成交量
│   ├── 📂 raw_chips/           # 籌碼面資料 (三大法人、當沖、外資持股)
│   ├── 📂 raw_margin/          # 信用交易資料 (融資融券、借券)
│   ├── 📂 raw_twse_per/        # 個股官方本益比、殖利率及淨值比
│   ├── 📂 raw_taifex/          # 期貨大盤外資多空未平倉
│   ├── 📂 raw_shareholding/    # 每週集保戶股權分散表
│   ├── 📂 raw_financial/       # FinMind 基本面財報
│   ├── 📂 features/            # 合併後的特徵 Parquet 檔案
│   ├── failed_dates.json       # 下載失敗日期快取
│   ├── no_finmind_data.json    # FinMind 空值快取
│   └── skip_dates.json         # 官方爬蟲跳過快取
├── 📂 models/                  # LightGBM 訓練模型檔 + feature_cols.json
├── 📂 reports/                 # 模擬交易績效報表 (CSV / Excel)
├── 📂 predictions/             # 每日推理結果與智慧掛單建議檔 (.txt)
├── 📂 scripts/                 # 核心演算法與處理腳本
│   ├── 📂 tools/
│   │   └── clean_stocks.py     # 自選股清單驗證與重複清理工具
│   ├── scraper.py              # 多源容錯資料爬蟲
│   ├── feature_engineering.py  # 核心特徵與標籤提取模組
│   ├── train.py                # LightGBM 多天期分類模型訓練器
│   ├── inference.py            # 多空分數預測排行榜 + 智慧限價掛單指引
│   ├── optimize_factors.py     # Optuna 貝葉斯超參數最佳化器
│   ├── optimize_trading_params.py # 交易策略與避險參數最佳化器 (Optuna TPE)
│   ├── validate_candidate_params.py # 候選風控參數體檢 (自動挑乾淨對照組 + 多起點對打)
│   ├── param_sensitivity.py    # 參數敏感度自動診斷器 (OFAT 掃描，解釋優化器選值)
│   ├── backtest.py             # 時光機單日回測器 (樣本外評估)
│   ├── utils.py                # 全系統共享股票解析與過濾工具
│   ├── stock_categories.json   # 產業分類與 ETF 全系統共享對照表
│   └── StockSync.py            # 雲端自動備份上傳工具 (調用 rclone)
├── 📂 tests/
│   ├── test_finmind.py         # FinMind 財報單元測試
│   ├── test_pipeline.py        # 全流程整合測試 (18 項 100% PASS)
│   └── test_scraper.py         # 證交所 API 單元測試
├── Auto_RUN.py                 # 一鍵順序執行全流程主控腳本
├── auto_pipeline.py            # 一鍵式自動化流水線入口
├── config.py                   # 系統中央控制面板
├── 📂 configs/                  # 最佳化參數設定資料夾
│   ├── best_factors.json       # 最佳化技術指標參數存檔
│   ├── best_trading_params.json # 最佳化交易與風控策略參數存檔 (實際部署中)
│   ├── best_trading_params_candidate.json # 最新一輪調參候選 (未部署，待體檢)
│   ├── best_factors_mode_a.json # 實驗模式 A 因子參數
│   ├── best_trading_params_mode_a.json # 實驗模式 A 風控參數
│   ├── best_trading_params_mode_b.json # 實驗模式 B 風控參數
│   └── best_trading_params_mode_b_oos.json # Stage C 潔淨 OOS 驗證凍結風控參數 (沿用模式 A 參數存檔，非獨立優化)
├── run_workflow_experiment.py  # 一鍵全自動雙階段實驗主控腳本
├── run_workflow_experiment_guide.md # 實驗主控台使用說明與架構指南
├── trading_sim.py              # 實戰級量化模擬交易器 (回測引擎)
├── analyze_real_pnl.py         # 實盤交易損益與永續持倉追蹤工具
├── trading_history/            # 實盤個人交易紀錄與歷史備份資料夾 (已 Git 忽略)
│   ├── 交易紀錄.xls            # 最新下載的券商交易紀錄
│   └── real_trade_history.csv  # 系統增量合併產生的永續交易歷史
├── Stocks.txt                  # 自選股 / 實質持倉清單
├── FINMIND_TOKEN.txt           # FinMind API 金鑰存放檔 (可選)
└── requirements.txt            # Python 依賴套件清單
```

</details>

---

## 🚀 快速開始

### Step 1 — 建立虛擬環境與安裝依賴

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Step 2 — 設定自選股清單

編輯根目錄的 `Stocks.txt`，每行一檔，欄位由少到多共五種格式（欄位越多、`inference.py` 判斷越精準）：

```text
2330                              # 格式 A：僅追蹤（不計算損益）
2317,161.0                        # 格式 B：有買進成本（顯示損益%）
2454,680.5,1000                   # 格式 C：完整持倉（顯示損益金額）
2454,680.5,1000,632.0             # 格式 D：再加買入日鎖定的 ATR 停損價
2454,680.5,1000,632.0,2026-06-25  # 格式 E：再加買入日期（YYYY-MM-DD）
```

> **格式 D 第 4 欄（買入日 ATR 停損價）**：買進成交後，把 `inference.py` 當日下單建議印出的「ATR停損」價填到第 4 欄，`inference.py` 就會用這個買入日鎖定的價格精確判停損（跟 `trading_sim.py` 一致）；**沒填也不會出錯**，只是會退回用「當日 ATR」估一個近似值，建議回填以求精確。

> **格式 E 第 5 欄（買入日期，YYYY-MM-DD）— 跑 `inference.py` 時差在哪？** 第 5 欄是讓 `inference.py` 的賣出判斷完全比照回測 `trading_sim.py` 的關鍵：
> - **有填買入日期**：賣出建議會把「持有天數」算進去——**D3 轉弱、移動止盈這兩種出場，都必須先抱滿 `MIN_HOLD_DAYS` 最少持有天數才會觸發**（停損是例外，不受最少天數限制），而且會啟用移動止盈判定（用買入日之後的最高收盤價來算回撤）。這才是和回測一模一樣的行為。
> - **沒填買入日期**：退回較簡略的舊行為——**無視持有天數，只要 D3 轉弱就建議賣**，也不做移動止盈判定。
>
> 1~4 欄照舊相容，第 5 欄是選填；想讓實盤下單表跟回測對得最齊，就把買入日期一起填上。

### Step 3 — 系統配置設定 (config.py)

所有系統參數統一集中在 [config.py](config.py)，開始前請確認以下關鍵設定：

| 參數 | 說明 |
|------|------|
| `TRAIN_INDUSTRIES` | 加入訓練與交易的產業板塊（自選股 `Stocks.txt` 必定保留） |
| `BUY_THRESHOLD` / `SELL_THRESHOLD` / `STOP_LOSS_PCT` | 買賣策略分數與停損門檻 |
| `START_DATE` / `FINMIND_FETCH_MODE` | 爬蟲下載的時間起點與過濾模式 |
| `RUN_OPTIMIZATION` / `FEAT_N_JOBS` / `TRAIN_N_JOBS` | 最佳化開關與多核心平行核心數 |

### Step 4 — 執行

> [!NOTE]
> `--step` / `-s` 支援完整拼寫與首字簡碼，例如 `--step download`、`-s download`、`-s d` 全數等價。

#### 方案甲：一鍵主控執行（生產流程）

```powershell
python Auto_RUN.py           # 完整生產流程：下載 → 重建特徵 → 推理 → 備份（不重訓）
python Auto_RUN.py -s d      # 僅增量下載今日資料
python Auto_RUN.py -s p      # 僅重建特徵與推理（不重訓；要換模型請手動 auto_pipeline.py -s train 並先把關）
python Auto_RUN.py -s b      # 僅執行雲端備份
```

#### 方案丁：實盤交易損益與永續持倉追蹤

```powershell
python analyze_real_pnl.py   # 自動讀取並累計實盤交易，產出 trading_history/real_trading_report.md
```
*(註：此步驟已整合至 `Auto_RUN.py` 全流程尾端，全流程執行成功後會自動觸發並印出報告；歷史檔案統一儲存於 `trading_history/` 底下)*

#### 方案乙：一鍵流水線執行（研發與最佳化流程）

```powershell
python auto_pipeline.py      # 完整研發流水線（Optuna 取決於 config.py 設定）
python auto_pipeline.py -s o # 單獨啟動 Optuna 調參（強制執行，無視 config.py）
python auto_pipeline.py -s f # 單獨重建特徵矩陣
python auto_pipeline.py -s t # 單獨訓練 LightGBM 模型
python auto_pipeline.py -s i # 單獨輸出今日推理結果
```

#### 方案丙：資料庫維護與補件 (scripts/scraper.py)

```powershell
python scripts/scraper.py            # 增量下載今日最新資料 (證交所 + FinMind)
python scripts/scraper.py -s twse    # 只抓證交所/期交所/集保 (免 Token)
python scripts/scraper.py -s finmind # 只抓 FinMind 基本面財報
python scripts/scraper.py -p 2330    # 針對特定股票補足歷史財報
python scripts/scraper.py -fc        # 重新更新全市場產業分類對照表
python scripts/scraper.py -c         # 掃描並刪除損毀或異常的歷史資料
```

> **提示（FinMind 財報）**：上面抓取財務報表（如 `-p 2330` 補歷史財報、或每日下載一併抓的月營收／季報）會用到 FinMind API。可在根目錄建立 `FINMIND_TOKEN.txt` 並貼入 API Token 拉高額度；**不填也能跑**，會走 FinMind 的免費限額模式。

#### 方案丁：實戰級量化模擬交易器 (trading_sim.py)

用於在指定歷史區間中進行 **Out-of-Sample（樣本外）資金與交易模擬**。本回測器完整模擬了真實的台股 T+2 交割機制（細分購買力與銀行實質餘額）、手續費與稅金、個股停損、移動止盈與大盤避險紅綠燈關卡。

預設參數會自動由 `config.py` 讀取，但您可以透過 CLI 參數動態覆蓋進行參數實驗：

```powershell
# 1. 以預設參數執行模擬 (預設區間: 2026-01-01 ~ 2026-06-30，初始資金: 100萬，最大持股: 5檔)
python trading_sim.py

# 2. 指定回測期間、初始資金與最大持倉上限
python trading_sim.py -s 2026-01-02 -e 2026-05-30 -c 2000000 -m 8

# 3. 實驗不同的風控與策略參數 (動態覆蓋 config.py 的預設參數)
python trading_sim.py --buy_threshold 12.0 --stop_loss -7.0 --panic_ma5 -0.008 --panic_breadth 0.25
```

**參數選項說明：**
- `-s, --start <YYYY-MM-DD>`：回測起始日期（預設值為 `SIM_DEFAULT_START`）
- `-e, --end <YYYY-MM-DD>`：回測結束日期（預設值為 `SIM_DEFAULT_END`）
- `-c, --capital <整數>`：回測初始資金（預設值為 `SIM_DEFAULT_CAPITAL`）
- `-m, --max_pos <整數>`：最大持倉上限檔數（預設值為 `MAX_POSITIONS`）
- `--panic_ma5 <浮點數>`：大盤 5 日滾動平均報酬率避險門檻（例如 `-0.010` 代表 -1.0%）
- `--panic_breadth <浮點數>`：全市場上漲比例避險門檻（例如 `0.30` 代表 30%）
- `--buy_threshold <浮點數>`：Day1 多空淨分數買入門檻百分比（例如 `10.0`）
- `--stop_loss <浮點數>`：個股固定停損百分比（例如 `-8.0`）
- `--ts_activation <浮點數>`：移動止盈啟動門檻百分比（例如 `10.0`）
- `--ts_pullback <浮點數>`：移動止盈回撤門檻百分比（例如 `-6.0`）

---

#### 方案戊：時光機樣本外單日回測器 (scripts/backtest.py)

針對**單一基準日期 (D)** 的走步驗證（Walk-forward Validation）工具。它會將時間軸限制在日期 D 之前（防止前視偏差），自動訓練 Day1~Day3 的 LightGBM 分類模型，並直接在 D 之後的 3 個交易日上執行預測，輸出真實命中率。

```powershell
# 語法：python scripts/backtest.py <YYYYMMDD 或 YYYY-MM-DD>
python scripts/backtest.py 2025-08-01
```

**回測產出說明：**
- 輸出 Day1 ~ Day3 全市場預測方向勝率與嚴選 Top-20 (或 Top-3) 強勢股的命中率與平均獲利。
- 自動加載 `Stocks.txt` 自選股，將其在該基準日產生的多空分數、預測漲跌、實際漲跌與方向預測結果完整以表格對比印出。

---

#### 方案己：交易策略與避險參數自動調參器 (scripts/optimize_trading_params.py)

用 Optuna 的 TPE 貝葉斯演算法，在歷史資料上自動幫你找出最好的一組避險與交易參數。評分機制採**市況加權（Regime-Robust）**：把回測期間依大盤實際走勢自動切成 Bull（多頭）／Sideways（震盪）／Bear（空頭）三段，各段分別算 Alpha、多空 Spread、Calmar 比率，依 `config.py § 2.4` 的權重加總後用 √天數正規化平均——天數太少的市況段不會過度主導分數。全期最大回撤超過容忍線時再額外扣分，逼優化器避開「單一市況內好看、跨市況交界爆倉」的角落解。

這樣做是為了不讓調參器只看到某一次「超級大牛市」的甜頭，就調出一套過度激進的策略，而是找出一套不管什麼行情都還撐得住的「全天候黃金風控配置」。

##### 1. 輸出行為：候選檔 vs 部署檔

搜尋結果**預設不會直接覆寫**正在使用的 `configs/best_trading_params.json`，而是寫入 `configs/best_trading_params_candidate.json`：

| 情境 | 行為 |
| :--- | :--- |
| 不加 `--deploy`（預設） | 寫入候選檔，部署檔不受影響，供你先用「候選未見過」的區間跑 `trading_sim.py` 對比驗證 |
| 加 `--deploy` | 直接覆寫 `best_trading_params.json`，`config.py` 啟動時立即自動套用 |

驗證後確認候選優於現行參數，手動複製即可部署：
```powershell
Copy-Item configs\best_trading_params_candidate.json configs\best_trading_params.json
```

##### 2. 執行方式與參數說明

本指令支援**簡寫（Short options）**與**完整長參數（Long options）**，且所有參數均有基於 `config.py` 的預設值：

*   **預設執行**（讀取 `config.py` 中的 `OPTIMIZATION_TRIALS` 作為搜尋輪數，預設為 600 輪；區間讀取 `TRADING_OPT_START_DATE`／`TRADING_OPT_END_DATE`，預設 `2022-01-02 ~ 2025-12-31`，初始資金 1,000,000 元，結果寫入候選檔）：
    ```powershell
    python scripts/optimize_trading_params.py --regime
    ```

*   **指定簡短參數執行**（搜尋 150 輪，從 2022-01-02 開始，2025-12-31 結束，初始資金 200 萬）：
    ```powershell
    python scripts/optimize_trading_params.py -t 150 -s 2022-01-02 -e 2025-12-31 -c 2000000 --regime
    ```

*   **驗證後直接部署**（加 `--deploy`，跳過候選檔，直接覆寫 `best_trading_params.json`）：
    ```powershell
    python scripts/optimize_trading_params.py --regime --deploy
    ```

##### 3. 命令列參數清單

| 短參數 | 長參數 | 類型 | 預設值 | 說明 |
| :--- | :--- | :--- | :--- | :--- |
| `-t` | `--trials` | `int` | `config.py` 中的 `OPTIMIZATION_TRIALS`（目前為 600） | 最佳化搜尋的總迭代輪數。 |
| `-s` | `--start` | `str` | `config.py` 中的 `TRADING_OPT_START_DATE`（目前為 `2022-01-02`） | 模擬交易起始日期 (`YYYY-MM-DD`)。 |
| `-e` | `--end` | `str` | `config.py` 中的 `TRADING_OPT_END_DATE`（目前為 `2025-12-31`） | 模擬交易結束日期 (`YYYY-MM-DD`)。 |
| `-c` | `--capital`| `int` | `1000000` | 模擬交易的起始資金。 |
| `-m` | `--max_pos`| `int` | `config.py` 中的 `MAX_POSITIONS`（目前為 5） | 同時持股的最大檔數限制。 |
| `-j` | `--jobs` | `int` | `1` | 並行線程數。 |
| `-wf` | `--walk_forward` | flag | `False` | 啟用 Walk-Forward 參數穩定性檢驗（切 4 個滾動窗口分別優化）。調參區間尾端會依 `WF_HOLDOUT_RATIO` 保留一段 holdout：四窗只在其前方搜尋，holdout 專門用來替候選向量排序。 |
| ✕ | `--regime` | flag | `False` | 市況過濾器模式：搜尋 Bull/Sideways 動態買入門檻與各市況持股檔數上限，取代靜態 `buy_threshold`。 |
| ✕ | `--recency_weight` | `float` | `1.0` | `-wf` 模式下的近期加權係數，`>1` 讓最新窗口主導中位數（例：`2` = 每窗口權重是前一窗的 2 倍）。 |
| ✕ | `--deploy` | flag | `False` | 直接寫入 `best_trading_params.json`（立即部署生效）；不加則寫入候選檔。 |

##### 4. 輸出結果與自動套用

`--deploy` 模式下，搜尋完成後最佳參數與回測指標會自動輸出並覆蓋存檔於 `configs/best_trading_params.json`；未加 `--deploy` 則寫入 `configs/best_trading_params_candidate.json`。兩者都會記錄**全區間整體績效**與**各市況（Bull/Sideways/Bear）個別的報酬率、最大回撤與得分**，供後續分析。

`config.py` 在被任何模組（回測、模擬、推理）載入時，會自動偵測並讀取 `best_trading_params.json`，動態覆寫內部的風控參數，使新參數立刻全系統生效——這也是為什麼未經驗證的候選參數不該直接寫入這個檔案。

---

#### 方案庚：參數敏感度自動診斷器 (scripts/param_sensitivity.py)

`optimize_trading_params.py` 只會吐出「最佳參數」這個黑箱結果，卻不告訴你**為什麼**、**調動它會怎樣**、**哪個參數才是瓶頸**。本工具用**單因子掃描 (OFAT)** 補上這塊：以 `configs/best_trading_params.json` 為基準，每次只動一個風控參數，跨「震盪市 / 大多頭」兩段相反市況回測，產出一份可逐欄判讀的敏感度報告，讓你看著數據手動修參數。

```powershell
# 1. 預設掃描 3 個高影響參數 (buy_threshold / panic_breadth / stop_loss)
python scripts/param_sensitivity.py

# 2. 掃描全部 6 個參數 (較久，含 ts_activation / ts_pullback / sell_threshold)
python scripts/param_sensitivity.py --full

# 3. 只掃描單一或多個指定參數 (逗號分隔，最快)
python scripts/param_sensitivity.py -p buy_threshold
python scripts/param_sensitivity.py -p ts_activation,ts_pullback,sell_threshold

# 4. 指定回測初始資金與最大持股數
python scripts/param_sensitivity.py -c 2000000 -m 5

# 5. 用上次的 JSON 數據「秒級重生報告」(不重跑回測，改判讀邏輯後重出報告用)
python scripts/param_sensitivity.py --from-json

# 6. 覆寫 OFAT 固定基準：在「滿倉狀態」重測出場類惰性參數 (見下方 NOTE)
#    輸出至獨立檔 reports/param_sensitivity_report_rescan.md，不覆寫主報告
python scripts/param_sensitivity.py -p ts_activation,ts_pullback,sell_threshold --base buy_threshold=5
```

**報告欄位與判讀（輸出至 `reports/param_sensitivity_report.md`）：**
- `策略報酬 / 大盤beta / Capture`：Capture = 策略報酬 ÷ 大盤報酬，**> 1 表勝過大盤（有 alpha）**，< 1 表只是在賭 beta 甚至跑輸。
- `平均曝險 / 空倉%`：量化資金利用率。**平均曝險 < 30% 代表資金常年空手**，該參數把你鎖在現金。
- `OptScore = Return − 2×MDD`：直接重現 `optimize_trading_params.py` 的評分邏輯，一眼看穿「為何優化器選了不交易」。
- 自動標籤：**「曝險旋鈕」**（一動就大幅改變市場參與度）、**「⚠ 跨市況不穩定」**（各區間最佳值不一致＝過擬合風險，靜態單一值無法通吃）。

> [!NOTE]
> OFAT 一次只動一個參數，**不會捕捉參數間的交互作用**（例如 `panic_breadth` 在「低門檻滿倉」情境下的效果）。若需檢視交互作用，須改用小型網格掃描。

---

> [!WARNING]
> #### ☁️ rclone 雲端備份注意事項
>
> 1. **執行檔需另行下載**：前往 [rclone 官網](https://rclone.org/downloads/) 下載 `rclone.exe`，放入 `venv/Scripts/` 或加入系統 PATH。
> 2. **金鑰安全**：`rclone config` 產生的金鑰已列入 `.gitignore` 與 `.agyignore`，**絕對禁止提交至 Git 倉庫或外洩**。

### Step 5 — 雙階段參數最佳化研發流程（調參工作流）

為了讓系統在實戰中達到最優表現，本專案設計了**因子最佳化**與**風控最佳化**的雙階段調參架構：

1. **第一階段：技術指標與因子最佳化 (Optimize Factors)**
   - **目的**：搜尋最適合目前選定板塊與自選股的技術指標週期參數（如均線長短、RSI/KD天數等），使機器學習模型預測最準確。
   - **執行指令**：`python auto_pipeline.py -s o`（**必須在模式 A，`BACKTEST_DATE="20250801"`**，確保 Optuna 評估窗口不碰 OOS 資料）
   - **產出**：儲存最佳技術指標參數至 `configs/best_factors.json`。
   - **後續步驟**：執行特徵重建與模型重訓，再跑 OOS 回測驗證因子是否真的更好：
     ```powershell
     python auto_pipeline.py -s f   # 用新因子重建特徵
     python auto_pipeline.py -s t   # 重訓模型
     python trading_sim.py --start 2025-08-02 --end 2026-06-18 -c 2000000  # OOS 驗證
     ```
   - **決策規則**：拿 OOS 結果（報酬 / MDD）與當前基準（先跑一次回測自行記錄）比較：
     - 新因子 OOS 報酬更高且 MDD 未明顯惡化 → 保留新 `best_factors.json`，繼續使用
     - 沒有改善或 MDD 更大 → 還原舊 `best_factors.json`，維持現狀
   - **⚠️ 注意**：`Auto_RUN.py`（模式 B）的因子優化評估窗口含近期牛市，分數天然偏高，**沒有乾淨 OOS 可以驗**，不能與模式 A 的分數直接比較，也不能作為因子好壞的決策依據。

2. **第二階段：交易策略與避險風控最佳化 (Optimize Trading Params)**
   - **目的**：在模型預測力固定下，搜尋最佳的實戰交易風控參數（大盤避險紅燈、市況動態買入門檻、各市況持股檔數上限），以最大化獲利率並抑制最大回撤 (MDD)。
   - **執行指令**：`python scripts/optimize_trading_params.py --regime`
   - **產出**：預設寫入候選檔 `configs/best_trading_params_candidate.json`，**不影響現行部署參數**。
   - **後續步驟**：跑 `python scripts/validate_candidate_params.py`（零參數）。它會自動把裁判區設在候選沒看過的區間、自動挑乾淨對照組、用 9 條多起點路徑對打，並依「報酬與回撤中位數雙贏」給結論。結論說勝出才手動複製為 `best_trading_params.json`（或加 `--deploy` 重跑直接部署）。`config.py` 會在初始化時自動偵測並動態覆寫預設常數，**全系統（回測、模擬、推理）立即套用新風控值**。

### Step 6 — 量化研發與實盤生產工作流 (模式 A 與 模式 B)

本系統把整個量化流程分成兩種模式：**模式 A（研究與策略驗證）** 以 2025-08-01 為界，**模式 B（實盤生產推理）** 則每天滾動重訓。這樣分開的好處是——研究階段不會不小心「偷看未來」（避免過擬合與前視偏差），上線之後又能讓模型每天吸收最新行情。

---

#### 1. 核心診斷與調參工具的定位、意義與執行時機

本系統配備了兩個重要的研發工具，分別負責「訊號層」的診斷與「執行層」的優化：

##### 🩺 訊號診斷器：`scripts/analyze_regime_stability.py`
*   **為什麼需要它（Why）**：
    模型（LightGBM）是靠「過去的資料長相」學會選股的。當大盤從兩萬點一路漲到四萬點，整個市場的性格就變了（也就是 **Regime Shift／市況轉變**）——原本好用的因子可能反過來失效（例如從「跌多了會反彈」變成「強者恆強」），或是特徵的數值分布整個跑掉。這支工具會算 **RankIC、選股單調性（Monotonicity）、特徵漂移度（PSI）、相關性漂移** 這幾個指標，幫你回答一個問題：*「模型現在的選股能力還健康嗎？有沒有哪個因子已經失靈了？」*
*   **什麼時候跑、想看什麼（When & Goal）**：
    *   **研究期（模式 A）**：剛訓練完因子與模型、想看看它在「沒看過的那段超級牛市（OOS）」表現如何時跑。重點是確認模型在**完全沒見過的行情裡**還能不能選出贏家——如果 OOS RankIC 還明顯是正的，代表底層邏輯沒問題。
    *   **實盤期（模式 B）**：**大約每個月一次，或遇到大盤重挫、風格突然轉換時**手動跑。重點是盯著特徵漂移（PSI）有沒有超標。如果 PSI ≥ 0.25 而且 RankIC 明顯走弱，代表該回到模式 A 重新挑選或設計因子了，而不是悶著頭重訓一遍。

##### 🎛️ 策略優化器：`scripts/optimize_trading_params.py`
*   **為什麼需要它（Why）**：
    風控參數（大盤避險紅燈、市況買入門檻、各市況持股檔數）如果只在一種市況下測，很容易調出「只適合那一種行情」的極端值。例如：熊市裡曝險設太高，一點正常波動就大幅回撤；大牛市裡避險太敏感，動不動就空手，結果少賺一大段。這支工具用 **Regime-Robust 加權評分**，把回測期間依大盤實際走勢切成 Bull／Sideways／Bear 三段分別打分再加權平均，外加全期 MDD 懲罰，靠 Optuna 找出一套「各種行情都還能撐」的黃金風控配置。
*   **什麼時候跑、想看什麼（When & Goal）**：
    *   **研究期（模式 A）**：先用 `analyze_regime_stability.py` 確認模型訊號健康後再跑。**優化區間的結束日一定要鎖在 `BACKTEST_DATE`（2025-08-01）以前**（`run_workflow_experiment.py` 會自動代入；手動跑則加 `-e 2025-08-01`），絕對不能讓 Optuna 偷看到 2025-08-01 之後那段超級牛市。先在歷史行情裡找出最好的風控，再拿去那段沒看過的牛市回測，看它「換個沒見過的環境還撐不撐得住」。
    *   **實盤期（模式 B）**：正式上線前，或市場剛走過一大段全新行情時，跑一次**涵蓋最新行情的全週期優化**（`-s config.TRADING_OPT_START_DATE -e <最新資料日>`，`run_workflow_experiment.py` 會自動代入）。把最新這段又猛又抖的行情也餵給 Optuna，免得它因為沒見過牛市的大波動，調出一套過度保守的參數（太早避險空倉、曝險太低），害策略在實盤牛市裡頻頻空手少賺。
    *   **手動單獨執行時**：預設不帶 `-s`/`-e` 即讀取 `config.py` 的 `TRADING_OPT_START_DATE`／`TRADING_OPT_END_DATE`（`2022-01-02 ~ 2025-12-31`，含 2022 完整熊市壓力樣本，終點刻意留白供裁判驗證），結果預設寫入候選檔不影響部署，詳見上方「方案己」。

---

#### 2. 🟢 模式 A：研究與策略驗證期 (Researcher Mode)

*   **配置設定**：確認 [config.py](config.py) 中的 `BACKTEST_DATE = "20250801"`。
*   **核心目的**：故意把 2025-08-01 到 2026-06-05 這段長達 10 個月、從兩萬多點漲到四萬多點的超級牛市留下來不給模型看，當成**「模型完全沒看過的乾淨考卷（樣本外 OOS）」**。在這個模式下，你可以反覆調整因子和風控，再拿這段 OOS 來驗證策略到底扛不扛得住。
*   **工作流與執行步驟（含為什麼這樣做）**：
    1.  **增量更新原始數據**：
        ```powershell
        python Auto_RUN.py --step download
        ```
    2.  **因子技術指標尋優**：
        ```powershell
        python auto_pipeline.py -s o
        ```
        *   *為什麼*：使用 Optuna 尋找最適合指定產業的技術指標參數（如均線窗口、KD週期），產生 `configs/best_factors.json`。
    3.  **重建特徵工程與訓練模型，並立即跑 OOS 回測驗證因子**：
        ```powershell
        python auto_pipeline.py -s f   # 用新 best_factors.json 重建特徵
        python auto_pipeline.py -s t   # 重訓模型（截止 2025-08-01）
        python trading_sim.py --start 2025-08-02 --end 2026-06-18 -c 2000000  # OOS 驗證
        ```
        *   *為什麼*：模型訓練嚴格截斷在 2025-08-01 之前，確保無前視偏差。OOS 回測（2025-08-02 起）是驗證新因子是否真的更好的唯一客觀依據——若 OOS 報酬高於當前基準且 MDD 未惡化，保留新因子；否則還原舊 `best_factors.json`。`Auto_RUN.py`（模式 B）的因子優化分數因含近期牛市資料，無法作為比較基準，**勿直接拿來判斷因子優劣**。
    4.  **訊號層健康診斷**（`analyze_regime_stability.py`）：
        ```powershell
        python scripts/analyze_regime_stability.py
        ```
        *   *為什麼*：評估模型在 2025-08-01 之後 OOS 超級牛市中的 RankIC 與 Alpha。如果 RankIC > 0.02 且 Top 1% Alpha 依然顯著，代表模型選股排序能力極佳，可以進入策略調參；否則需重新設計特徵。
    5.  **交易風控參數優化**（`optimize_trading_params.py`）：
        ```powershell
        python scripts/optimize_trading_params.py -s 2022-01-02 -e 2025-08-01 -j 12 -wf --regime --deploy
        ```
        *   *為什麼*：搜尋結束日期必須鎖在 2025-08-01（`BACKTEST_DATE`）。起點含 2022 完整熊市壓力樣本。讓 Optuna 在歷史多空循環中優化出風控參數（大盤避險門檻、市況買入門檻、各市況持股檔數），不讓它偷看未來的超級牛市。這裡加 `--deploy` 是因為它是研究流程的一環，直接寫回部署檔供下一步 OOS 回測驗證；手動單獨調參時預設不加 `--deploy`，結果先落到候選檔驗證過再部署（見「方案己」）。
    6.  **樣本外（OOS）模擬交易回測**（`trading_sim.py`）：
        ```powershell
        python trading_sim.py --start 2025-08-02 --end 2026-06-18 -c 2000000
        ```
        *   *為什麼*：使用步驟 5 優化出的 `configs/best_trading_params.json`，在完全沒看過的 OOS 超級牛市區間執行模擬交易。如果此時的 Return 與 MDD（Return - 2.0*MDD）依然非常優異，代表整個量化系統的泛化能力極強，即可準備進入實盤。

---

#### 3. 🔵 模式 B：實盤生產推理期 (Production & Live Mode)

當策略在模式 A 通過嚴格的樣本外驗證，準備每日獲取最新下單建議與部位管理時切換為此模式。

*   **配置設定**：修改 [config.py](config.py) 中的 `BACKTEST_DATE = None`。
*   **核心目的**：
    *   實盤的時候大盤已經四萬點，股價和成交量的量級跟兩萬點完全是兩回事。如果模型還只吃 2025-08-01 以前的舊資料，就認不出 2025-08 ~ 2026-06 這段牛市才冒出來的新型態（像高價股、權值股的飆升盤），預測力會大打折扣。
    *   所以把它設成 `None` 之後，系統會把訓練的時間界線改成**每天往前滾動（例如用最新一天往回推 2.5 年）**，讓模型每天都能補上最新的市場知識。
*   **日常運作與工作流**：
    1.  **實盤上線前/定期執行風控優化**：
        ```powershell
        python scripts/optimize_trading_params.py -s 2022-01-02 -e <今日或最新資料日> -j 12 -wf --regime --recency_weight 2 --deploy
        ```
        *   *為什麼*：在進入實盤前，必須把最新這段行情（含最新牛熊循環）納入 Optuna 的優化區間，終點設到最新資料日（不像模式 A 得留白給乾淨 OOS）。`--recency_weight 2` 讓 Walk-Forward 最新窗口的權重是最舊窗口的數倍，避免中位數被過時窗口稀釋。這樣優化器才能見識到牛市的真實波動度，優化出一套適合當下高點行情的「黃金風控配置」，避免因為避險過度敏感而在實盤中被震盪洗出場或錯失行情。
    2.  **每日收盤後執行一鍵主控**（通常在 15:30 三大法人資料更新後）：
        ```powershell
        python Auto_RUN.py
        ```
        *   *為什麼*：這會一鍵自動完成所有生產流程：增量下載當日數據 -> 依據最新數據滾動重訓最新模型 -> 載入最新風控參數並推理出明日具體掛單建議 -> 調用 rclone 自動備份預測報告至 Google Drive，讓您可以用手機即時查看明日開盤買賣掛單。

---

#### 4. 🎛️ 一鍵全自動雙階段實驗腳本 ([run_workflow_experiment.py](run_workflow_experiment.py))

如果您希望一鍵自動執行模式 A 與模式 B 的所有研發步驟（包括因子調參、Time-Decay 網格搜尋、特徵工程、模型重訓、訊號診斷、策略調參、模擬交易，以及**候選參數是否優於現行部署參數的把關驗證**），而不需要手動干預或等待，我們提供了一個一鍵式實驗控制腳本 [run_workflow_experiment.py](run_workflow_experiment.py)。

本腳本會在運行前自動備份您的中央配置 [config.py](config.py) 與歷史參數，並在執行結束後（不論成功或失敗）**百分之百 safe 還原**，不影響您的實盤日常生產環境。

##### ① 執行方式與參數
```powershell
# 1. 預設執行（因子調參跑 400 輪，風控調參跑 400 輪，初始資金 200 萬，適合過夜計算）
python run_workflow_experiment.py

# 2. 自訂調參輪數與資金 (模式 A 因子調參 50 輪，風控調參 150 輪，初始資金 300 萬)
python run_workflow_experiment.py -f 50 -t 150 -c 3000000

# 3. 每週例行巡檢（跳過所有 Optuna 貝葉斯最佳化，沿用既有因子與風控參數，僅重算特徵/模型/模擬/推理）
#    ▶ 每週推薦指令：一週新資料對 Optuna 搜尋影響極小，沿用既有參數可大幅縮短執行時間
#    ※ 只產出報告：結束時 models/、特徵檔、參數檔全部還原，實驗預測移到 reports/，不會更換生產系統
python run_workflow_experiment.py --skip_optuna

# 4. 沿用現有 best_factors.json（跳過因子優化），但仍執行 Optuna 風控調參（每季適用）
python run_workflow_experiment.py --skip_factor_opt --fresh

# 5. 忽略所有斷點續傳，強制全部重跑（含所有 Optuna 步驟，每年或大事件後適用）
python run_workflow_experiment.py --fresh
```

##### ② 命令列參數清單

| 短參數 | 長參數 | 類型 | 預設値 | 說明 |
| :--- | :--- | :--- | :--- | :--- |
| `-f` | `--factor_trials` | `int` | `400` | 模式 A 因子調參最大搜尋輪數 |
| `-fe` | `--factor_early_stopping` | `str` | `"150"` | 因子調參早停輪數（`None` 代表不啟用）|
| `-t` | `--trading_trials` | `int` | `400` | 風控調參最大搜尋輪數 |
| `-te` | `--trading_early_stopping` | `str` | `"150"` | 風控調參早停輪數 |
| `-c` | `--capital` | `int` | `2000000` | 回測與優化的初始資金 |
| ✕ | `--skip_factor_opt` | flag | `False` | 跳過模式 A 因子調參，沿用現有 `best_factors.json` |
| ✕ | `--skip_optuna` | flag | `False` | **跳過所有 Optuna 最佳化**（因子調參 + 模式 A/B 風控調參），但強制重算特徵、模型、Time Decay、診斷、模擬、推理（結束時生產 `models/`、特徵檔、參數檔全數還原，實驗預測移至 `reports/`）。**每週例行巡檢推薦**：一週新資料對 Optuna 搜尋影響極小，沿用既有參數即可大幅縮短執行時間。首次執行需先有完整結果（`best_factors_mode_a.json`、`best_trading_params_mode_a/b.json` 必須存在）。|
| ✕ | `--fresh` | flag | `False` | 忽略所有 Checkpoint，強制全部重跑（含所有 Optuna 步驟）|

##### ③ 實驗產出報告與備份存檔
執行完畢後，系統會自動在 `reports/` 目錄生成一份詳細的 Markdown 對比報告 [reports/workflow_experiment_report.md](reports/workflow_experiment_report.md)，其中包含：
*   **關鍵績效指標對比**：模式 A（樣本外超級牛市）與模式 B（全週期含牛市）的區間報酬、最大回撤 (MDD) 與 Calmar 比率對比。**注意：模式 B 這欄是樣本內（優化窗 = 回測窗）績效，且 `trading_sim.py` 用單一靜態模型全區間預測（無 walk-forward 重訓），訓練集又涵蓋回測期前約 70%，故封面數字含 lookahead 灌水，不能當實盤預期，也不能直接拿來判斷該不該部署——真正該看的是下面兩個獨立驗證章節。**
*   **潔淨 OOS 風控泛化驗證 (Stage C)**：凍結風控參數於雙模型（Model A 下界／Model B 上界）回測未見區間，夾收真實前瞻泛化力，獨立章節呈現。回答的問題是：**「風控參數本身有沒有過擬合於優化窗？」**
*   **⚖️ 候選 (mode_b) vs 現行 (incumbent) 潔淨 OOS 回測比較**：同一模型（本輪最新訓練的 Model B）、同一回測區間（Model B 的保留 OOS 視窗 `mode_a_oos_start ~ 最新資料日`，刻意避開樣本內前段以排除 lookahead 對「越激進越撈假錢」參數的系統性偏袒），唯一切換風控參數：**候選** = 本輪剛優化的 `best_trading_params_mode_b.json`；**現行** = 本次執行前已部署的 `best_trading_params.json`。回答的問題是：**「這輪優化出來的參數，實際上打不打得贏現在正在跑的參數？」**並自動產出「建議部署 / 不建議部署」結論句。上面的 Stage C 驗證的是「過不過擬合」，這裡驗證的是「贏不贏現行」，兩者目的不同，缺一不可。
    *   **判準是雙贏**：報酬與最大回撤同時不劣於現行才寫「建議部署」。（舊版只比報酬，會在「報酬贏、回撤爆掉」時照樣建議部署，與「不可拉高回撤換報酬」的策略不變量衝突。）MDD 解析失敗時會明確標示判準已降級、不可據以部署。
    *   **⚠️ 本節只排除「模型」的 lookahead，沒排除「風控參數」的 lookahead**：模式 B 的風控調參區間為 `TRADING_OPT_START_DATE ~ 最新資料日`，**完整涵蓋**本節使用的 OOS 視窗；現行參數若同樣由模式 B 產出亦然。也就是說兩邊都在各自的樣本內被評分，上面說的「系統性偏袒越激進的寬鬆參數」在參數層級並未被排除。本節能回答的是「同樣看過這段資料的兩組參數誰表現好」，**不等同前瞻泛化力**。要取得參數層級的乾淨對照，請改用 `scripts/validate_candidate_params.py`（它會依參數檔的 `date_range` 自動檢查，重疊時拒絕給出部署建議）。
*   **最佳化風控參數對比**：展示 Optuna 在兩模式下搜尋出的黃金參數差異（如大盤避險紅燈、個股停損線的漂移）。
*   **獨立存檔參數與診斷**：
    *   模式 A 訊號診斷報告存檔於 [reports/mode_a_regime_stability_report.txt](reports/mode_a_regime_stability_report.txt)。
    *   模式 A 風控參數存檔於 `configs/best_trading_params_mode_a.json`。
    *   模式 B 風控參數存檔於 `configs/best_trading_params_mode_b.json`。
    *   Stage C 潔淨 OOS 驗證使用的凍結風控參數與模式 A 相同，另存一份於 `configs/best_trading_params_mode_b_oos.json` 供對照。

##### ④ Checkpoint 斷點續傳機制

實驗支援自動續傳，**中途崩潰或手動 Ctrl+C 後，重新執行同一指令即可從斷點續跑**。主要 Checkpoint 檔案如下：

| Checkpoint 檔案 | 命中時跳過的暫時步驟 | 估計節省 |
| :--- | :--- | :--- |
| `configs/best_factors_mode_a.json` | 模式 A 因子調參（Optuna 400 輪）| 1~3 小時 |
| `reports/mode_a_regime_stability_report.txt` | 模式 A 特徵重建 + 模型訓練 + 訊號診斷 | 20~40 分鐘 |
| `configs/best_trading_params_mode_a.json` | 模式 A 風控調參（Optuna 400 輪）| 2~4 小時 |
| `configs/best_trading_params_mode_b.json` | 模式 B 全部步驟（特徵重建 + 模型重訓 + 風控調參）| 3~6 小時 |
| `reports/workflow_experiment_results.json`（`cmp_candidate_oos_*`／`cmp_incumbent_oos_*` 欄位） | 候選 vs 現行潔淨 OOS 回測（B7.5） | 數分鐘 |
| `reports/workflow_experiment_results.json`（Stage C 回測欄位） | Stage C 下界（Model A）／上界（Model B）OOS 回測 | 數分鐘 |

> 💡 候選 vs 現行的比較結果會跟著模式 B 風控參數一起作廢重算：只要 `best_trading_params_mode_b.json` 因優化器程式碼/旗標變動而重新優化，checkpoint 會自動判定 `cmp_*` 過時並在下次執行時重新回測，不需手動介入或加 `--fresh`。

報告判讀詳解請參閱 [run_workflow_experiment_guide.md](run_workflow_experiment_guide.md)。

---

#### 5. 📝 實驗報告判讀後的部署與 Paper Trading 前瞻驗證自動化 (2026-06-18 建立)

> 跑完 `run_workflow_experiment.py` 拿到 [reports/workflow_experiment_report.md](reports/workflow_experiment_report.md) 後，這是「如何照報告把利潤最大化」的標準處理流程。**避免日後忘記，完整記錄於此。**

##### ① 正確判讀報告（別被封面數字騙了）
> 這裡一樣不放具體數字（原因見上方「系統績效」），只談**怎麼看報告**。

報告封面那個 mode B 全週期績效是**樣本內（in-sample）的**，也就是模型「看過」這段資料才跑出來的成績，不能當成實盤會有的表現，**也不能拿來判斷該不該部署**——`trading_sim.py` 全區間用單一靜態模型預測，訓練集又蓋過回測期前約 70%，全週期比較還會系統性偏袒「越激進越能撈假利潤」的寬鬆參數，曾實測出候選與現行在全週期上的排名，換到潔淨 OOS 後完全反轉。判斷該不該部署，只看下面這兩個獨立驗證章節，兩者目的不同、缺一不可：

*   **🧪 潔淨 OOS 風控泛化驗證 (Stage C)**：雙模型 bracket——下界是 Model A（沒偷看未來、參數凍結），上界是 Model B（有看過那段行情）。回答「**風控參數本身有沒有過擬合**」。
    **怎麼判讀**：下界是「完全不偷看未來」的最保守底線，最值得信。**上界有時會是負的，這是方法本身的特性，不代表 Model B 變差了**——Stage C 的門檻是拿 Model A 的訊號校準出來的，可是 Model B 看過後來的牛市後，分數的高低標準已經整個位移，硬套舊門檻自然會挑錯股票。換個角度看，這其實說明本系統的超額報酬 **很大一部分來自「風控參數會跟著市況調整」**，而 Mode B 每天滾動重訓、定期重新優化參數，正是在維持這個能力。

*   **⚖️ 候選 (mode_b) vs 現行 (incumbent) 潔淨 OOS 回測比較**：同模型、同（乾淨 OOS）區間，只換風控參數，直接對決「本輪候選」與「現在正在跑的參數」。回答「**這輪候選打不打得贏現行**」。報告結尾會直接寫出「建議部署 / 不建議部署」的結論句（判準＝報酬與回撤雙贏）——**這是本報告內唯一該用來決定要不要覆蓋 `best_trading_params.json` 的依據**，不是報告封面數字，也不是 Stage C bracket（bracket 沒過擬合不代表贏得了現行參數，兩者是獨立問題）。但要注意本節的 OOS 視窗只對「模型」乾淨、對「風控參數」不乾淨（兩邊的調參區間都涵蓋它），參數層級的乾淨對照要另外跑 `scripts/validate_candidate_params.py`。

##### ② 部署 mode_b 風控（僅在報告結論寫「建議部署」時才做）
> ⚠️ 候選不一定比現行好——已有實測案例是候選在潔淨 OOS 明顯輸給現行，若看到報告就無腦部署等於主動把報酬砍掉一大截。**先看上面「⚖️ 候選 vs 現行」章節的結論句，寫「不建議部署」就到此為止，維持現行 `best_trading_params.json` 不動即可。**

只有結論寫「建議部署」時才執行：
```powershell
Copy-Item configs\best_trading_params_mode_b.json configs\best_trading_params.json -Force
```
`config.py` 啟動時自動讀取覆寫。

##### ③ 每日一鍵（已自動化，無腦使用）
收盤後（約 15:40 三大法人更新完）：
```powershell
python Auto_RUN.py -s all
python paper_trading\record_paper_trades.py
```
依序執行：(1) `Auto_RUN.py -s all`（下載→重建特徵→推理→備份 Drive，**不重訓**）→ (2) `record_paper_trades.py`（自動記錄掛單簿）。原本包裝這兩步的 `run_daily.ps1` 已於 2026-09-02 刪除。

##### ④ 掛單簿自動記錄器 `paper_trading/record_paper_trades.py`
**完全無前視偏差**地把每日預測轉成可驗證的交易紀錄：
1. 解析 `predictions/prediction_<date>.txt` 的買/賣掛單 → 自動新增列到 `paper_trading/trades.csv`（掛單日 = 次一交易日）。
2. 隔日該交易日價格到位後，依**真實次日價格**自動判定成交：
   - **買（限價）**：次日 `最低價 ≤ 建議掛單價` 才成交（填成交價）；否則 `N`（限價買不到 → 搓合率原始資料）。
   - **賣（開盤賣）**：以次日 `開盤價` 成交。
3. FIFO 配對賣單 → 自動算買進持倉的 `出場價 / 持有天數 / 損益%`（已扣 0.585% 摩擦）。
4. **冪等**（重跑同日不重複）；次一交易日尚未產生的掛單維持 pending，下次自動回補。
- 用法：`python paper_trading\record_paper_trades.py`（最新預測）或 `-d 20260618`（指定基準日）。

> **設計邊界（刻意不做，交給 `trading_sim.py`）**：`總資產 / 損益金額 / 股數` 需完整資金配置與 T+2 交割模擬，本工具不重造引擎、只填無歧義的 `損益%`。要完整資產曲線/Excel 報表，直接跑 `python trading_sim.py --start <上線日> --end <今日>`。

##### ⑤ 監控與加碼決策門檻
- **每週**：`python scripts\analyze_regime_stability.py` 看 RankIC / PSI。RankIC 轉弱或 PSI ≥ 0.25 → 模型在 regime 轉換中退化，降載或暫停。
- **加碼門檻**：紙上累計報酬 ≥ **+2%** 且 MDD 未破 -32%（操作性風控門檻，非績效宣稱）→ 開始小額實單；持續正向且訊號健康（RankIC > 0.02）→ 放大資金；報酬轉負或 MDD 逼近 -32% → 停手，執行「§ 重訓時機判讀」。
- **驗證期**：建議 1~2 個月且最好涵蓋一次 regime 切換（震盪↔牛↔熊）。
- 詳見 [paper_trading/README.md](paper_trading/README.md)。

---

#### 6. 🔁 重訓時機判讀 — 何時需要重跑 `run_workflow_experiment.py`

> **核心原則**：不要市場一抖動就急著重訓（會變成過度優化），也別拖到績效崩了才重訓（反應太慢）。底下用幾個客觀指標幫你抓「該動手了」的時機。

##### 📅 定期排程（無論指標如何）

| 頻率 | 動作 | 指令 |
| :--- | :--- | :--- |
| **每週** | 訊號健康巡檢 + 實驗全流程（跳過 Optuna 重調；只出報告，不更換生產模型與參數） | `python run_workflow_experiment.py --skip_optuna` |
| **每季**（3 個月）| 輕量全流程更新（跳過因子調參，含 Optuna 風控調參） | `python run_workflow_experiment.py --skip_factor_opt --fresh` |
| **每年**（或大事件後）| 完整重跑含因子重搜 | `python run_workflow_experiment.py --fresh` |

##### 🚨 指標觸發條件（看到即刻執行對應動作）

以下數字均可在 `run_workflow_experiment.py` 輸出 / `analyze_regime_stability.py` 報告中直接讀到：

**🟡 警告（加強監控，下週確認是否持續）**

| 在哪裡看 | 指標 | 當前健康值 | 警告門檻 |
| :--- | :--- | :--- | :--- |
| Section 1 滾動RankIC | 60日滾動 RankIC | +0.0269 | < 0.020 且連續下滑 |
| Section 2 OOS全期 | OOS RankIC | +0.0251 | < 0.015 |
| Section 4 PSI | `atr18_pct` PSI | 0.172（中度） | > 0.25 進入嚴重 |
| Section 5 IC Drift | Top 特徵漂移值 | 0.071（RS_1d） | 同一特徵 > 0.08 且 OOS IC 為負 |
| Lambda 網格結果 | 最佳 Lambda | 0.0 | 轉為 ≥ 0.003 |

**🔴 緊急（本週內執行 `--skip_factor_opt --fresh` 重跑）**

| 在哪裡看 | 指標 | 觸發條件 | 意義 |
| :--- | :--- | :--- | :--- |
| Section 2 | OOS Bear RankIC | < -0.01（目前 +0.007） | 熊市選股全面失效 |
| Section 7 SHAP | `atr18_pct` SHAP方向 | IS_SHAP_M 與 OOS_SHAP_M **正負號反轉** | 核心特徵機制逆轉 |
| Mode A OOS 回測結果 | 報酬率 | **< 0%** | 模型在新市況無 alpha |
| Mode A OOS 回測結果 | MDD | **> -40%** | 風控失控 |
| Stage C 下界 | 報酬率 | **< 0%** | 凍結參數完全失泛化，停止真錢操作 |
| Section 6 動能疊加 | 強動能組 RankIC | **< 弱動能組 RankIC**（目前 0.161 vs 0.088） | 動能因子失效，市場轉均值回歸 |

**⛔ 停損停扣（立即暫停實倉，等模型重訓完再說）**

- Stage C 下界報酬 < -5%（不只是 0%，是顯著負值）
- Section 7 中 `fini_net`、`sitc_net` 同時 SHAP 方向反轉
- Mode B IS 報酬 < Mode A OOS 報酬 × 3（說明 IS 優勢幾乎消失）

##### 🎯 重訓後必做確認清單

```powershell
# 1. 確認 Lambda 設定已更新到 config.py（workflow 會還原，需手動改回）
# 2. 看報告「⚖️ 候選 vs 現行 潔淨 OOS 回測比較」結論句（判準＝報酬與回撤雙贏）
#    寫「不建議部署」就跳過第 3 步，維持現行參數
# 2.5 該節只排除模型的 lookahead、沒排除風控參數的 lookahead；
#     要參數層級的乾淨對照就跑（零參數，會自動挑乾淨對照組 + 9 條多起點）：
python scripts/validate_candidate_params.py

# 3. 只有結論寫「建議部署」才複製最新 Mode B 參數：
Copy-Item configs\best_trading_params_mode_b.json configs\best_trading_params.json -Force

# 4. 驗證 Stage C 下界仍 > 0%（如果變負，只能用 paper trading 驗證不能投真錢）
# 5. 看 Mode A OOS 回測 MDD 是否 < -35%（超過代表風控參數需更寬鬆）
# 6. 比較新舊 Lambda 網格贏家是否一致（0.0 → 0.002 代表市場記憶縮短）
```

##### ⚠️ 重訓不能解決的問題

- **Stage C 下界 MDD 長期 > -30%**：這本來就是「最保守底線」，凍結參數天生就比不上 Mode B 會隨市況調整的版本。別為了讓 Stage C 數字好看而硬調參數。
- **市場結構性大轉變**（像 AI 泡沫破裂、台海危機）：這種全新局面重訓也預見不了，得重新設計特徵才行。
- **Stage C 上界一直是負的**：代表 Model A 跟 Model B 的分數分布差太多，Stage C 這套方法已經不管用了——這時改看 `analyze_regime_stability.py` Section 9 的 OOS 回測就好。

---

### Step 7 — 執行系統整合測試

在提交程式碼或更動主要演算法前，請確保 18 項關鍵整合測試 100% 通過：

```powershell
python tests/test_pipeline.py
```

---

## ⚙️ 核心策略參數

### 1. 交易執行與基本風控參數
| 參數 | 預設值 | 說明 |
|------|--------|------|
| `BUY_THRESHOLD` | `10.0%` | Day1 多空淨分數達此值才觸發買進 |
| `SELL_THRESHOLD` | `0.0%` | Day3 多空淨分數低於此值觸發賣出 |
| `STOP_LOSS_PCT` | `-8.0%` | 固定停損線（`ATR_STOP_ENABLED = True` 時被 ATR 動態值覆蓋，僅作 fallback）|
| `MAX_POSITIONS` | `5 檔` | 最大同時持股數 |
| `FEE_RATE` | `0.1425%` | 單邊券商手續費（**全系統唯一定義處**；券商調降／談折讓時只改 [config.py](config.py) 此行，例 6 折 ⇒ `0.000855`）|
| `TAX_RATE` | `0.3%` | 賣出證交稅（非當沖） |
| `LOT_SIZE` | `1000 股` | 交易單位（1 張）；買進股數無條件捨去到此倍數 |
| `ODD_LOT_ENABLED` | `False` | 高價股零股買進開關；`False`=純整張、`True`=買不起整張退而吃揭示賣價買零股 |
| **總交易摩擦成本** | **≈ 0.585%** | 模型選股獲利需超越此值才有淨利 |

### 2. 系統性大盤避險與移動追蹤止盈參數
| 參數 | 預設值 | 說明 |
|------|--------|------|
| `MKT_PANIC_MA5` | `-1.0%` | 大盤 5 日滾動平均報酬率避險紅燈門檻 |
| `MKT_PANIC_BREADTH` | `30.0%` | 全市場上漲家數比例避險紅燈門檻 |
| `TS_ACTIVATION_PCT` | `10.0%` | 個股浮動盈利達到此百分比時，開啟移動追蹤止盈 |
| `TS_PULLBACK_PCT` | `-6.0%` | 啟動移動止盈後，自最高收盤價回撤此百分比執行停利出場 |

### 2.2 ATR 動態停損（`config.py § 2.2`）
> 依個股 18 日 ATR 波動自動調整停損距離，解決固定停損「牛市正常回撤即被洗出」的問題。停損 = 買入成本 × (1 − `ATR_STOP_MULTIPLIER` × `atr18_pct`)，受上下限保護。`ATR_STOP_ENABLED = False` 時退回 `STOP_LOSS_PCT` 固定值。

| 參數 | 預設值 | 說明 |
|------|--------|------|
| `ATR_STOP_ENABLED` | `True` | ATR 動態停損總開關 |
| `ATR_STOP_MULTIPLIER` | `1.5` | 停損距離 = N 倍 ATR（越大越寬鬆，越小越容易觸發）|
| `ATR_STOP_FLOOR_PCT` | `-15.0%` | 停損絕對下限（防低流動性股異常 ATR 導致停損過寬）|
| `ATR_STOP_CEILING_PCT` | `-5.0%` | 停損絕對上限（防牛市正常回撤即觸發停損）|

### 2.3 市況過濾器（趨勢市進攻、震盪市防守）
> 依昨日的大盤趨勢自動切換買入門檻，解掉固定 `BUY_THRESHOLD`「多頭少賺、震盪爆倉」的兩難（回測在牛市段與震盪段都有改善、也勝過單純跟著大盤跑）。`trading_sim.py` 與 `inference.py` 共用同一套邏輯。**只有在沒明確指定 `buy_threshold` 時才會生效**（用 CLI 覆寫、或 `param_sensitivity.py` 的靜態掃描都不受影響）。

| 參數 | 預設值 | 說明 |
|------|--------|------|
| `REGIME_ADAPTIVE_ENABLED` | `True` | 市況過濾器總開關 |
| `REGIME_BUY_THRESHOLD` | `{Bull:5.0, Sideways:21.5, Bear:99.0}` | 各市況對應的 Day1 買入門檻（Bull 低門檻進攻／Bear 實質空倉）|
| `REGIME_BULL_TREND` | `0.0015` | 大盤 10 日均日報酬 > 此值判為 Bull（趨勢導向，不用 breadth 以涵蓋權值股窄牛市）|
| `REGIME_BEAR_TREND` | `-0.002` | 大盤 10 日均日報酬 < 此值判為 Bear，其餘為 Sideways |
| `REGIME_TREND_WINDOW` | `10` | 市況趨勢判定的滾動視窗天數（2026-06-16：20→10 去滯後，避免牛市起漲被誤判 Sideways）|

> **研究方向備忘**：把 Bull 進一步拆成多種 subtype（全面牛／窄牛／修正牛／尾聲牛等）各自套用不同交易規則的方向已實驗過，目前判斷言之過早：進場確認機制才剛上線，要等它累積一段足夠長的實盤前瞻（live OOS）觀察後，再評估是否需要更細的市況分層，避免又在同一段歷史資料上疊規則。

### 2.3a 動能混合排序確認天數 Hysteresis（`config.py § 2.3a`）
> Bull regime 需連續達到此天數，才啟用 30/70 動能混合排序（0.30 × D1 分數 + 0.70 × RS_20d 百分位排名）；任何一天非 Bull 立即重置為 0。防止熊牛轉換振盪期假突破誤觸動能模式（如 April 2025 關稅衝擊）。計數器 stateless，每日從歷史 regime 序列重算，無需跨日持久化。

| 參數 | 預設值 | 說明 |
|------|--------|------|
| `MOMENTUM_BULL_CONFIRM_DAYS` | `3` | 連續 Bull 天數門檻，達到才啟用動能混合排序 |

### 2.4 風控優化目標函式權重與全期 MDD 懲罰（`config.py § 2.4`，`optimize_trading_params.py`）
> Optuna 風控調參的評分公式 `combined_score`，其權重與回撤懲罰皆集中於 `config.py`（嚴禁寫死）。**改動後須重跑優化才生效**（並會自動重建交易參數 checkpoint）。

| 參數 | 預設值 | 說明 |
|------|--------|------|
| `PORTFOLIO_ALPHA_WEIGHT` | `0.6` | per-regime 組合 Alpha 權重（核心）|
| `PORTFOLIO_SPREAD_WEIGHT` | `0.2` | per-regime 多空 Spread 權重（輔助）|
| `CALMAR_SCORE_WEIGHT` | `0.2` | per-regime Calmar 權重；想更重視回撤可調高 |
| `MDD_TOLERANCE` | `20.0%` | 全期最大回撤容忍線，超過此值才開始扣分 |
| `MDD_PENALTY_WEIGHT` | `0.30` | 每超出 1% 全期 MDD 的線性扣分權重（設 `0` 停用）|
| `SCORE_TRADING_DAYS_PER_YEAR` | `252` | per-regime 報酬年化用的交易日數 |
| `SCORE_ANN_FACTOR_MAX` | `4.0` | 年化倍率上限，防天數過少的 regime 年化後爆炸 |

> **評分邏輯**：`combined_score = Σregime[ ALPHA·alpha + SPREAD·spread + CALMAR·calmar ] − MDD_PENALTY_WEIGHT · max(0, 全期MDD% − MDD_TOLERANCE)`。前半段是各市況分開加總，看不到「市況交界處（例如 Bull 直接轉崩盤）」那種跨段的大回撤，所以後半段再用一個全期 MDD 懲罰把它補回來。
>
> **calmar 的分子必須先年化**：舊版直接拿「該 regime 交易日連續複利」的累積報酬當分子，天數越多灌得越大，而分母只算這些日子自己的回撤（壞日子已被抽掉）。後果是天數最多的那一段單項就吃掉幾乎整個分數，其餘權重形同不存在，並系統性獎勵「全押單一市況」——其代價落在市況交界的全期回撤，per-regime 曲線看不到。年化之後三個 regime 的 calmar 才可比。
>
> **`MDD_PENALTY_WEIGHT` 2026-08-27 由 `0.05` 調為 `0.30`**：舊值下超標的全期回撤只被扣掉極小的分數，回撤實質不參與排序，於是優化器結構性地只送出高曝險候選、而部署判準又要求報酬與回撤雙贏，兩者互相矛盾。診斷過程與驗證結果見 [scripts/EXPERIMENTS_PENDING.md](scripts/EXPERIMENTS_PENDING.md)。

### 3. 機器學習樣本大跌懲罰 (MDD 避險機制) 參數
| 參數 | 預設值 | 說明 |
|------|--------|------|
| `SAMPLE_WEIGHT_DROP_THRESHOLD` | `-5.0%` | 大跌門檻。若未來 3 天內有任一天大跌超過此值，該樣本將會被懲罰 |
| `SAMPLE_WEIGHT_PENALTY` | `2.0` 倍 | 樣本懲罰權重倍數。強制模型在學習過程中避開具有大跌風險的個股 |

### 4. 絕對與相對混合標籤 (方案 C) 設計參數
| 參數 | 預設值 | 說明 |
|------|--------|------|
| `LABEL_STRONG_QUANTILE` | `0.80` (前 20%) | 強勢股橫截面相對排名分位數門檻 |
| `LABEL_WEAK_QUANTILE` | `0.20` (後 20%) | 弱勢股橫截面相對排名分位數門檻 |
| `LABEL_STRONG_MIN_RET` | `0.0%` (0.00) | 強勢股 (Class 2) 絕對報酬率必須大於此值，否則歸為中性 (大崩盤防線) |
| `LABEL_WEAK_MAX_RET` | `-2.0%` (-0.02) | 跌幅大於此值強制歸類為弱勢股 (Class 0) |
| `LABEL_BASIS` | `"close"` | 標籤報酬起算點。`"close"`＝訊號日收盤；`"next_open"`＝T+1 開盤（實際可成交） |
| `ADJUST_EX_RIGHTS` | `False` | 技術指標、大盤／板塊報酬與標籤是否改用還原除權息價格 |
| `FIX_GROWTH_FEATURES` | `False` | 營收成長改用月營收、EPS 成長逐季計算且分母取絕對值。**以上三者須與 `models/` 成對切換並重訓、通過把關** |

### 5. 智慧限價掛單 (限價搓合機制) 參數
| 參數 | 預設值 | 說明 |
|------|--------|------|
| `ORDER_MARKUP_HIGH_SCORE` | `30.0` | D1 多空預測信心分數達此值，使用高溢價幅度 |
| `ORDER_MARKUP_MID_SCORE` | `20.0` | D1 多空預測信心分數達此值，使用中溢價幅度 |
| `ORDER_MARKUP_HIGH_PCT` | `+2.5%` | 高溢價幅度比例，用於開盤搶進強勢股 |
| `ORDER_MARKUP_MID_PCT` | `+2.0%` | 中溢價幅度比例 |
| `ORDER_MARKUP_LOW_PCT` | `+1.5%` | 標準買入加價限價幅度比例 |
| `FILL_REQUIRE_TRADE_THROUGH` | `False` | 回測盤中成交判定。`False`＝當日最低價 ≤ 限價即成交；`True`＝須穿價（最低價 < 限價，即低至少一個 tick），只碰到限價視為排不到隊。開盤價 ≤ 限價的開盤成交不受影響 |
| `SIM_EXECUTABLE_ORDERS` | `True` | 回測掛單可執行性。`True`＝每日只替開盤前的空位掛單（同 `inference.py` 的 [優先買進]），沒成交就空著，盤中停損釋出的檔位當日不重用；`False`＝舊行為（沿排名往下試到成交），僅供重現舊結論 |

---

## 📈 回測架構說明

```mermaid
flowchart LR
    A["📅 2020-01-01\n數據回溯起點"] -->|"[In-Sample] 模型訓練與驗證資料"| B["🔑 2025-08-01\nBACKTEST_DATE\n(訓練╱驗證分界點)"]
    B -->|"[Out-of-Sample] 樣本外實戰回測"| C["🚀 今日\n(特徵庫每日更新)"]
    
    style A fill:#f5f5f5,stroke:#ccc,color:#333
    style B fill:#ffeaa7,stroke:#fdcb6e,color:#333,stroke-width:2px
    style C fill:#dff9fb,stroke:#81ecec,color:#333,stroke-width:2px
```

> **樣本外（Out-of-Sample）保證**：模型只用 `2025-08-01` 以前的資料訓練（由 `config.py` 的 `BACKTEST_DATE` 設定），這天之後的所有模擬與回測，模型都「沒看過」，所以不會有偷看未來（前視偏差）的問題。

---

## 🧭 已知限制與下一步

> 這節記的是**目前還沒解掉的結構性問題**，不是修復紀錄——歷史變更看 git log，實驗結論與已否決方向看 [scripts/EXPERIMENTS_PENDING.md](scripts/EXPERIMENTS_PENDING.md)。

### 現行部署參數已經看過裁判區
`run_workflow_experiment.py` 模式 B 以「最新資料日 + `--deploy`」產出實盤參數。這是刻意設計（實盤部署本來就該用全部可得資料調參），代價是**部署檔沒有任何乾淨區間可以驗證它**。後果：

- 不能拿部署檔當對照去判一個守紀律的候選——對照會系統性偏袒部署檔，任何調參終點守在 `TRADING_OPT_END_DATE` 的候選都不可能贏。`scripts/validate_candidate_params.py` 會自動偵測並改用乾淨基準，`run_workflow_experiment.py` 的 B7.5 報告也會標註這一層 lookahead 未被排除。
- 要恢復「候選 vs 現行」的公平對照，只能等部署檔調參終點之後累積出夠長的區間（至少要能容納數個完整持有週期），或改以乾淨基準重新建立部署基準線。**這件事目前未解**，換基準會讓帳面數字明顯變差（因為原本的數字有相當比例是樣本內），需要先接受這個落差。

### Walk-Forward 的四個窗口高度重疊
窗口長度取擬合區間 65%、步進取剩餘的三分之一，相鄰窗口重疊比例極高，四窗還共享一大段共同區間。所以「四窗中位數」不是四個獨立樣本，穩定度統計（IQR／CV）會**低估**真實的不穩定程度——即使如此，多數維度仍被判為不穩定。窗口切法尚未重新設計。

> 2026-08-31 試過用尾端 holdout 讓向量選擇離開四窗看過的區間，**實測否決**（代價大於病本身，見 [scripts/EXPERIMENTS_PENDING.md](scripts/EXPERIMENTS_PENDING.md)）。目前排序仍在四窗看過的區間上做，**這個問題仍未解**；同輪上線的「選向量改用部署判準」則被裁判區驗證有效並保留。

### 多起點路徑同樣高度重疊
`validate_candidate_params.py` 的 9 條路徑起點只差十幾個交易日，反映的是「起點敏感度」而非獨立抽樣。離散度大就代表結論脆弱，故輸出把逐路徑數字全印出來供判讀，不要只看中位數。

### 每窗 Optuna 未固定亂數種子
`-wf` 為每個窗口各建一個 `optuna.create_study()`，沒有指定 sampler seed，配 `-j` 多執行緒後更不具決定性，**同一條指令跑兩次會得到不同候選**。需要重現某一輪結果時目前沒有辦法。

### 評估指標尚未納入「對大盤 alpha」
方法論鐵律要求以「無 lookahead 下界 + 對大盤 alpha」評估，但 `trading_sim.py` 的終端摘要只輸出區間報酬與最大回撤，體檢器也只解析這兩項。候選對候選的相對比較不受影響（同一區間下報酬差即等於 alpha 差），但缺少「有沒有贏過大盤」的絕對判讀。

> 2026-08-27 已用零路徑 event study 單獨量測過選股端的 alpha，結論**不樂觀且會改變投入方向**（重點：`RankIC` 健康不代表 alpha 吃得到，診斷基準必須用實際進場價而非收盤到收盤）。數字與完整推論見 [scripts/EXPERIMENTS_PENDING.md](scripts/EXPERIMENTS_PENDING.md) 的「已結案診斷：進場訊號的預測力全部落在隔日跳空」。工具化（把 alpha 納入常規輸出）仍未做。

### MDD 容忍線是否過鬆未經驗證
目標函式只在全期最大回撤超過 `MDD_TOLERANCE` 時才線性扣分。實際跑出來的候選回撤常已逼近甚至越過該線，代表這條線對本策略幾乎不構成約束，回撤實質上只靠權重裡的 Calmar 那一項在管。想真正壓低回撤，該調的是 `MDD_TOLERANCE`／`CALMAR_SCORE_WEIGHT` 的配置，**而不是多跑幾輪搜尋**——但這需要另做實驗，尚未進行。

---

## 🛡️ 開發與提交規範

- **中央設定檔**：所有常數與 ML 配置均在 [config.py](config.py) 修改，禁止在模組腳本中硬編碼。
- **新增特徵**：修改 `feature_engineering.py` 後，必須執行 `auto_pipeline.py -s f` 重建 parquet 並重新訓練。
- **編輯自選股**：直接修改 `Stocks.txt`，可用 `python scripts/tools/clean_stocks.py` 自動清理重複代碼。
- **提交前**：涉及核心程式碼修改時，務必執行 `python tests/test_pipeline.py` 確認全數通過；若僅修改說明文件（如 `README.md`、`AGENTS.md`）或非代碼配置（如 `.gitignore`、`.agyignore`），則無須執行測試。

---

## 📄 免責聲明

本系統所有預測結果與回測報告僅供量化研究參考，**不構成任何實際投資建議**。投資涉及風險，請自行審慎評估。
