# -*- coding: utf-8 -*-
"""
run_workflow_experiment.py — 模式 A 與 模式 B 雙階段量化研發與風控自動化實驗主控台
========================================================================
本臨時腳本用於一鍵全自動執行模式 A (研究驗證期) 與模式 B (實盤生產期) 的全流程實驗。
您可以放著電腦讓它自動執行，執行完畢後會自動生成對比報告，並百分之百還原您的設定檔。

所有回測日期均為動態推算：模式 A 截斷日讀自 config.BACKTEST_DATE，OOS 起始日 = 截斷日 +1，
所有結束日 = data/raw_price/ 掃描到的最新資料日。以下步驟中的日期僅為示意，實際以執行時推算為準。

執行步驟包括：
1. 備份 config.py, best_factors.json, best_trading_params.json
2. 【模式 A 流程】(研究驗證期，截斷於 BACKTEST_DATE)：
   - 切換 BACKTEST_DATE = 截斷日, RUN_OPTIMIZATION = True, OPTIMIZATION_TRIALS = FACTOR_TRIALS
   - 因子調參 (auto_pipeline.py -s o)
   - 重建特徵 (auto_pipeline.py -s f)
   - Time-Decay Lambda 網格搜尋：逐一訓練並以 OOS RankIC 選最佳 lambda，再以最佳 lambda 重訓模型 A
   - OOS 訊號診斷 + SHAP 漂移 (scripts/analyze_regime_stability.py) 並保存報告
   - 歷史風控參數調參 (scripts/optimize_trading_params.py --regime --deploy，限於截斷日以前)
   - 在 OOS 未見區間跑模擬交易 (trading_sim.py)，評估歷史風控之泛化力
3. 【模式 B 流程】(實盤生產期，含最新牛市)：
   - 切換 BACKTEST_DATE = None, RUN_OPTIMIZATION = False (沿用模式 A 的最佳因子以節省時間)
   - 重建特徵 (auto_pipeline.py -s f) + 重訓模型 B (auto_pipeline.py -s t)，含最新牛市數據
   - 全週期風控參數調參 (config.TRADING_OPT_START_DATE ~ 最新資料日，recency_weight=2)
   - 全週期模擬回測 (trading_sim.py)，評估候選 (mode_b) 完整策略表現
   - 候選 vs 現行比較 (B7.5)：僅在 Model B 的潔淨 OOS 視窗 (排除 lookahead 汙染的樣本內前段) 上，
     以同模型同區間分別回測候選 (mode_b) 與「執行前已部署」的現行參數，直接判定本輪候選是否打得贏
     現行部署參數，並在報告產出建議部署 / 不建議部署結論
   - 推理預測 (auto_pipeline.py -s i)，產生明日掛單建議
4. 【C 段：潔淨 OOS 風控泛化驗證】：以凍結於模式 A 的風控參數回測未見區間，
   分別搭 Model A (下界，無 lookahead 但退化) 與 Model B (上界，含最新訓練但有 lookahead) 夾收真實泛化力
5. 還原所有設定與備份，並生成對比報告 reports/workflow_experiment_report.md
"""
import os
import sys
import shutil
import re
import subprocess
import time
import json
import hashlib
import argparse
import threading
import config as _cfg

# 強制設定標準輸出/錯誤編碼為 UTF-8，防止 Windows 終端機 (CP950/Big5) 遇到 Emoji 拋出 UnicodeEncodeError
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

# ── 1. 實驗核心配置 (最上面易於手動調整的變數，也支援執行時 CLI 參數覆蓋) ────────
# ⚙️ 因子最佳化設定 (scripts/optimize_factors.py)
FACTOR_TRIALS         = _cfg.OPTIMIZATION_TRIALS    # 從 config.py 讀取，保持單一來源
FACTOR_EARLY_STOPPING = _cfg.EARLY_STOPPING_ROUNDS  # 從 config.py 讀取，保持單一來源

# 🎛️ 交易風控最佳化設定 (scripts/optimize_trading_params.py)
TRADING_TRIALS         = _cfg.OPTIMIZATION_TRIALS    # 從 config.py 讀取，保持單一來源
TRADING_EARLY_STOPPING = _cfg.EARLY_STOPPING_ROUNDS  # 從 config.py 讀取，保持單一來源

# 💰 模擬交易基本設定
CAPITAL        = 2000000          # 回測與優化的初始資金 (200 萬)

# 路徑定義
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(BASE_DIR, "config.py")

def get_config_backtest_date():
    """自中央控制面板 config.py 讀取 BACKTEST_DATE 設定，若為 None 或格式不符則使用預設值 20250801"""
    if not os.path.exists(CONFIG_PATH):
        return "20250801"
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            content = f.read()
        m = re.search(r'BACKTEST_DATE\s*=\s*["\'](\d{8})["\']', content)
        if m:
            return m.group(1)
    except Exception:
        pass
    return "20250801"

# 🗓️ 模式 A 研究截斷日期 (YYYYMMDD)；OOS 起始日 = 截斷日 +1；所有回測結束日 = 最新資料日 (自動偵測)
MODE_A_CUTOFF_DATE = get_config_backtest_date()   # ← 自動從 config.py 讀取，若 config.py 為 None 則預設為 "20250801"
# 注意：是否跳過模式 A 因子調參，請使用 CLI 參數 --skip_factor_opt，而非在此修改
BEST_FACTORS_PATH = os.path.join(BASE_DIR, "configs", "best_factors.json")
BEST_TRADING_PARAMS_PATH = os.path.join(BASE_DIR, "configs", "best_trading_params.json")
STABILITY_REPORT_PATH = os.path.join(BASE_DIR, "reports", "regime_stability_report.txt")

# 備份路徑
CONFIG_BAK = CONFIG_PATH + ".workflow.bak"
BEST_FACTORS_BAK = BEST_FACTORS_PATH + ".workflow.bak"
BEST_TRADING_PARAMS_BAK = BEST_TRADING_PARAMS_PATH + ".workflow.bak"


def format_val_for_config(val):
    """將參數值格式化為 config.py 的 Python 代碼格式"""
    if val is None or str(val).strip().lower() == "none":
        return "None"
    return str(val).strip()


def get_latest_data_date():
    """掃描 data/raw_price/ 目錄，自動偵測最新已下載的資料日期，回傳 YYYY-MM-DD 字串。"""
    import glob as _glob
    from config import RAW_PRICE_DIR as price_dir   # 唯一來源：config.py § 0
    if not os.path.isdir(price_dir):
        fallback = time.strftime("%Y-%m-%d")
        print(f"  [警告] 找不到 data/raw_price/，以今日 {fallback} 作為回測結束日")
        return fallback
    files = _glob.glob(os.path.join(price_dir, "*_price.csv"))
    dates = [
        m.group(1)
        for f in files
        for m in [re.match(r"(\d{8})_price\.csv", os.path.basename(f))]
        if m
    ]
    if not dates:
        fallback = time.strftime("%Y-%m-%d")
        print(f"  [警告] data/raw_price/ 無有效資料，以今日 {fallback} 作為回測結束日")
        return fallback
    latest = max(dates)
    return f"{latest[:4]}-{latest[4:6]}-{latest[6:]}"


def update_config_var(var_name, new_val_str):
    """安全地用正則表達式更新 config.py 中的變數值"""
    if not os.path.exists(CONFIG_PATH):
        print(f"[錯誤] 找不到 config.py: {CONFIG_PATH}")
        return False
        
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        content = f.read()
    
    # 匹配 var_name = value 格式，忽略註解，支援字串、數字、布林值與 None，且允許縮排但排除已被註解之行
    pattern = rf'^(\s*{var_name}\s*=\s*)([^\n#]+)'
    replacement = rf'\g<1>{new_val_str}'
    
    new_content, count = re.subn(pattern, replacement, content, flags=re.MULTILINE)
    if count == 0:
        print(f"[警告] 無法更新 config.py 中的 {var_name}")
        return False
        
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        f.write(new_content)
    print(f"  [Config變更] {var_name} = {new_val_str}")
    return True


def run_cmd(cmd_list, description=""):
    """執行命令，並將輸出實時印出，同時捕獲輸出"""
    if description:
        print(f"\n>>> 正在執行: {description}")
    print(f"    指令: {' '.join(cmd_list)}")
    
    start_time = time.time()
    process = None
    try:
        # 強制子進程使用 UTF-8 編碼輸出
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        
        # 創建 subprocess
        process = subprocess.Popen(
            cmd_list,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="ignore",
            cwd=BASE_DIR,
            env=env
        )
        
        lines = []
        
        def reader():
            try:
                for line in process.stdout:
                    sys.stdout.write("    " + line)
                    sys.stdout.flush()
                    lines.append(line)
            except Exception:
                pass

        # 啟動背景線程讀取輸出，避免阻塞主線程的信號處理
        t = threading.Thread(target=reader, daemon=True)
        t.start()
        
        # 主線程以 time.sleep 進行非阻塞式循環等待，以確保 Ctrl+C (KeyboardInterrupt) 可以在 Windows 上被即時捕獲
        while t.is_alive() or process.poll() is None:
            time.sleep(0.1)
            if not t.is_alive() and process.poll() is None:
                # 讀取線程已結束但進程尚未結束，可能已到達 EOF，給予短暫緩衝後檢查
                try:
                    process.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    # 超時說明讀取線程異常崩潰，而進程仍在運行且可能因 pipe 滿而堵塞
                    print("⚠️ [警告] 輸出讀取線程已提前終止，但子進程仍在運行。可能發生管道阻塞，正在終止子進程...")
                    process.terminate()
                    try:
                        process.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        process.kill()
                    break
                
        rc = process.wait()
        elapsed = time.time() - start_time
        
        if rc != 0:
            print(f"!!! [錯誤] 執行失敗，錯誤代碼: {rc}，耗時: {elapsed:.1f} 秒")
            # 拋出異常以便於 try-finally 機制捕獲
            raise RuntimeError(f"Command {' '.join(cmd_list)} failed with code {rc}")
            
        print(f"✓ [完成] 耗時: {elapsed:.1f} 秒")
        return "".join(lines), elapsed
        
    except KeyboardInterrupt:
        print(f"\n⚠️  [使用者中斷] 偵測到 Ctrl+C！正在安全終止子進程...")
        if process:
            try:
                process.terminate()
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                print("  子進程未能在 3 秒內結束，執行強制關閉 (Kill)...")
                process.kill()
            print("✓ 子進程已安全關閉。")
        raise KeyboardInterrupt


def parse_sim_output(stdout_str):
    """從 trading_sim.py 的 stdout 中解析區間報酬與最大回撤"""
    ret_match = re.search(r"區間報酬:\s*([+-]?\d+\.?\d*)%", stdout_str)
    mdd_match = re.search(r"最大回撤:\s*-?(\d+\.?\d*)%", stdout_str)
    
    ret_val = float(ret_match.group(1)) if ret_match else None
    mdd_val = float(mdd_match.group(1)) if mdd_match else None
    return ret_val, mdd_val


def load_trading_params(filepath):
    """載入風控參數 JSON，並確保包含 'best_params' 鍵值且非空"""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"找不到風控參數檔案: {filepath}")
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    if "best_params" not in data:
        raise KeyError(f"在 {os.path.basename(filepath)} 中找不到 'best_params' 鍵值，請檢查優化/調參程式輸出結構是否變動！")
    params = data.get("best_params", {})
    if not params:
        raise ValueError(f"在 {os.path.basename(filepath)} 中的 'best_params' 為空，請檢查優化/調參是否成功運行！")
    return params


# 「改了就必須重跑風控優化」的 config.py 常數清單（compute_opt_signature 用）。
# 存在的理由：目標函式的權重、向量選擇規則、搜尋空間邊界全都住在 config.py，不在腳本裡。
# 只雜湊腳本原始碼時，「只調 MDD_PENALTY_WEIGHT 而不動腳本」會讓指紋不變，於是靜默沿用
# 舊權重下優化出來的參數——正是指紋機制本來要防的情況。新增同類常數時要一起加進來。
OPT_SIGNATURE_CONFIG_KEYS = (
    # § 2.4 Optuna 風控調參評分函式權重 → 改了等於換了目標函式
    "PORTFOLIO_ALPHA_WEIGHT", "PORTFOLIO_SPREAD_WEIGHT", "CALMAR_SCORE_WEIGHT",
    "MDD_TOLERANCE", "MDD_PENALTY_WEIGHT",
    "SCORE_TRADING_DAYS_PER_YEAR", "SCORE_ANN_FACTOR_MAX",
    # § 4 Walk-Forward 向量選擇 → 改了等於換了「從候選池選哪一個」的規則
    "WF_STABILITY_CV_WARN", "WF_STABILITY_CV_BAD",
    "WF_HOLDOUT_RATIO", "WF_HOLDOUT_MIN_DAYS", "WF_SELECT_RULE",
    # § 10.5 搜尋空間邊界 → 改了等於換了搜得到的解集合
    "TRADING_PARAM_BOUNDS",
    # § 2 ~ § 2.3 模擬器行為：trading_sim.run_simulation 讀取、且「不會」被 best_trading_params.json 覆寫的常數
    # → 改了等於換了評分所在的回測世界，既有參數應視為過時。
    # ⚠️ 刻意排除被 config.py § 11 依部署檔覆寫的常數（BUY/SELL_THRESHOLD、STOP_LOSS_PCT、MKT_PANIC_*、
    #    TS_*、MIN_HOLD_DAYS、ORDER_MARKUP_PCT、REGIME_BUY_THRESHOLD、REGIME_BULL/BEAR_TREND、
    #    REGIME_MAX_POSITIONS）：它們的值跟著部署檔變，放進來會讓每次部署新參數都誤判 checkpoint 失效。
    "MAX_POSITIONS", "FEE_RATE", "TAX_RATE", "LOT_SIZE", "ODD_LOT_ENABLED", "FILL_REQUIRE_TRADE_THROUGH",
    "SIM_EXECUTABLE_ORDERS",
    "REGIME_ADAPTIVE_ENABLED", "REGIME_TREND_WINDOW", "REGIME_TREND_MIN_PERIODS",
    "REGIME_EXIT_PARAMS", "EXIT_REGIME_LAG", "ENTRY_BULL_CONFIRM_DAYS", "MOMENTUM_BULL_CONFIRM_DAYS",
    "ATR_STOP_ENABLED", "ATR_STOP_MULTIPLIER", "ATR_STOP_FLOOR_PCT", "ATR_STOP_CEILING_PCT",
    # 回測股票母體（scripts/utils.filter_stocks_by_train_industries）
    "TRAIN_INDUSTRIES",
)


def compute_opt_signature(opt_cmd):
    """為風控優化建立指紋，用於判定既有 checkpoint 是否仍然有效。

    指紋涵蓋三項「會讓既有風控參數失效」的來源：
      1. scripts/optimize_trading_params.py 原始碼 → 捕捉目標函式 / 搜尋空間的**程式碼**變動
         （例如加入 regime_* 動態門檻）。
      2. 傳入優化器、會影響搜尋行為的 CLI 旗標（如 --regime、-wf）→ 捕捉旗標變動。
      3. OPT_SIGNATURE_CONFIG_KEYS 列出的 config.py 常數值 → 捕捉目標函式權重、向量選擇規則、
         搜尋空間邊界的**設定值**變動。第 1 項抓不到這些，因為它們不在腳本裡。

    日期 / 資金 / jobs 等執行環境參數不納入（屬模式定義或環境，不應觸發重優化）。
    任一來源變動都會讓指紋改變，使 run_workflow_experiment 拒絕沿用過時的
    best_trading_params_mode_a/b.json，改為重新優化，避免靜默套用舊參數。
    """
    h = hashlib.sha256()
    opt_src = os.path.join(BASE_DIR, "scripts", "optimize_trading_params.py")
    with open(opt_src, "rb") as f:
        h.update(f.read())
    flags = sorted(a for a in opt_cmd if a.startswith("--") or a in ("-wf",))
    h.update("|".join(flags).encode("utf-8"))
    # sort_keys 確保 dict 型常數（TRADING_PARAM_BOUNDS）的雜湊不受宣告順序影響；
    # default=repr 讓 tuple 以外的非 JSON 型別也能穩定序列化而不是拋例外。
    for _k in OPT_SIGNATURE_CONFIG_KEYS:
        _v = json.dumps(getattr(_cfg, _k, None), sort_keys=True, default=repr)
        h.update(f"{_k}={_v}".encode("utf-8"))
    return h.hexdigest()


def _atomic_copy(src, dst):
    """原子備份：先複製到暫存檔再 os.replace，避免磁碟空間不足/中斷時留下截斷的備份檔。
    若直接寫 dst 中途失敗，後續啟動的「自動還原」會把損毀檔還原回主檔。"""
    tmp = dst + ".tmp"
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def backup_models(suffix):
    """將 models/ 目錄下的所有模型備份，加上指定的 suffix (例如 .mode_a)"""
    model_dir = os.path.join(BASE_DIR, "models")
    if not os.path.exists(model_dir):
        return
    for name in ["lgbm_model_1.txt", "lgbm_model_2.txt", "lgbm_model_3.txt", "feature_cols.json"]:
        src = os.path.join(model_dir, name)
        if os.path.exists(src):
            shutil.copy2(src, src + suffix)
            print(f"  [模型備份] 備份 {name} -> {name}{suffix}")


def restore_models(suffix):
    """還原指定 suffix 的模型到 models/ 目錄下"""
    model_dir = os.path.join(BASE_DIR, "models")
    if not os.path.exists(model_dir):
        return False
    restored_any = False
    for name in ["lgbm_model_1.txt", "lgbm_model_2.txt", "lgbm_model_3.txt", "feature_cols.json"]:
        src = os.path.join(model_dir, name + suffix)
        dst = os.path.join(model_dir, name)
        if os.path.exists(src):
            shutil.copy2(src, dst)
            restored_any = True
            print(f"  [模型還原] 還原 {name}{suffix} -> {name}")
    return restored_any


# ── 執行前狀態快照（生產模型 + 特徵檔）──────────────────────────────────────
# 為什麼要有：流程中途會重訓 Model A/B，並以實驗因子重建特徵檔。舊版結束時 models/ 停在新訓練的
# Model B，但 config.py／best_factors.json／best_trading_params.json 卻還原成執行前 → 生產環境變成
# 「沒把關過的新模型 + 舊參數」（EXPERIMENTS_PENDING.md 鐵律 #7／#8）。
# 故結束時（含例外）一律把 models/ 與特徵檔還原成執行前狀態；兩者必須一起還原——
# 只還原模型，舊模型的 feature_cols 可能對不上實驗重建的特徵檔，推論時缺欄會靜默變 NaN。
# 實驗產出的 Model B 仍保留在 models/*.mode_b，是否採用由使用者看完報告後自行決定。
PRE_RUN_SNAPSHOT_DIR = os.path.join(BASE_DIR, "models", "_workflow_pre_run")
_SNAPSHOT_MODEL_FILES = ("lgbm_model_1.txt", "lgbm_model_2.txt", "lgbm_model_3.txt", "feature_cols.json")


def snapshot_pre_run_state():
    """把執行前的 models/ 與特徵檔存進 PRE_RUN_SNAPSHOT_DIR。"""
    os.makedirs(PRE_RUN_SNAPSHOT_DIR, exist_ok=True)
    for name in _SNAPSHOT_MODEL_FILES:
        src = os.path.join(BASE_DIR, "models", name)
        if os.path.exists(src):
            _atomic_copy(src, os.path.join(PRE_RUN_SNAPSHOT_DIR, name))
    if os.path.exists(_cfg.FEATURES_PARQUET):
        _atomic_copy(_cfg.FEATURES_PARQUET,
                     os.path.join(PRE_RUN_SNAPSHOT_DIR, os.path.basename(_cfg.FEATURES_PARQUET)))


def restore_pre_run_state():
    """把 PRE_RUN_SNAPSHOT_DIR 還原回 models/ 與特徵檔；沒有快照時回傳 False。"""
    if not os.path.isdir(PRE_RUN_SNAPSHOT_DIR):
        return False
    for name in _SNAPSHOT_MODEL_FILES:
        src = os.path.join(PRE_RUN_SNAPSHOT_DIR, name)
        if os.path.exists(src):
            _atomic_copy(src, os.path.join(BASE_DIR, "models", name))
    parquet_bak = os.path.join(PRE_RUN_SNAPSHOT_DIR, os.path.basename(_cfg.FEATURES_PARQUET))
    if os.path.exists(parquet_bak):
        _atomic_copy(parquet_bak, _cfg.FEATURES_PARQUET)
    return True


def models_fingerprint(suffix=""):
    """models/ 的短指紋（見 scripts/utils.model_fingerprint）；suffix=".mode_b" 取 Model B 備份檔。"""
    from scripts.utils import model_fingerprint
    return model_fingerprint(os.path.join(BASE_DIR, "models"), suffix)


def fmt_pct(val):
    if val is None or val == "N/A":
        return "未完成"
    try:
        return f"{float(val):+.2f}%"
    except (ValueError, TypeError):
        return str(val)


def fmt_mdd(val):
    if val is None or val == "N/A":
        return "未完成"
    try:
        return f"-{float(val):.2f}%"
    except (ValueError, TypeError):
        return str(val)


def fmt_calmar(ret, mdd):
    if ret is None or mdd is None or ret == "N/A" or mdd == "N/A":
        return "未完成"
    try:
        r = float(ret)
        m = float(mdd)
        if m == 0:
            return "N/A"
        return f"{r / m:.2f}"
    except (ValueError, TypeError):
        return "未完成"


def fmt_param_val(val, suffix=""):
    if val is None or val == "N/A":
        return "未完成"
    try:
        rounded = round(float(val), 10)
        return f"{rounded:g}{suffix}"
    except (ValueError, TypeError):
        return f"{val}{suffix}"


def write_experiment_report(res):
    """將實驗結果對比寫入 Markdown 報告"""
    report_dir = os.path.join(BASE_DIR, "reports")
    os.makedirs(report_dir, exist_ok=True)
    report_path = os.path.join(report_dir, "workflow_experiment_report.md")

    mode_a_p = res["mode_a"].get("params", {})
    mode_b_p = res["mode_b"].get("params", {})
    args_info = res["args"]

    def _load_stability(path):
        if not os.path.exists(path):
            return {}
        try:
            with open(path, "r", encoding="utf-8") as f:
                d = json.load(f)
            return {k: v.get("stability", "") for k, v in d.get("walk_forward_metrics", {}).items() if isinstance(v, dict)}
        except Exception:
            return {}

    stab_a = _load_stability(os.path.join(BASE_DIR, "configs", "best_trading_params_mode_a.json"))
    stab_b = _load_stability(os.path.join(BASE_DIR, "configs", "best_trading_params_mode_b.json"))

    def fmt_stab(key):
        _map = {"穩定": "✅ 穩定", "需注意": "⚠️ 需注意", "不穩定": "❌ 不穩定"}
        sa = _map.get(stab_a.get(key, ""), stab_a.get(key, "—"))
        sb = _map.get(stab_b.get(key, ""), stab_b.get(key, "—"))
        return f"A:{sa} / B:{sb}"

    # 風控參數對比表：只列「實際落在搜尋空間內」的參數（見 scripts/optimize_trading_params.py:
    # suggest_trial_params）。sell_threshold / stop_loss / ts_activation / ts_pullback / min_hold_days
    # 已移出搜尋（部署時由 config.REGIME_EXIT_PARAMS 依市況覆蓋、停損由 ATR 動態接管），故不再列出。
    # 表格改由參數檔實際鍵值驅動：未收錄的新參數會自動追加至表尾，避免表格與搜尋空間再度脫節。
    PARAM_DESC = {
        "buy_threshold":       ("靜態買入門檻",   "%",   "非 regime 模式下，D1 多空預測分數觸發買進的百分比。"),
        "regime_bull_buy":     ("牛市買入門檻",   "%",   "牛市趨勢下，D1 多空預測分數觸發買進的百分比（市況動態門檻）。"),
        "regime_sideways_buy": ("橫盤買入門檻",   "%",   "橫盤趨勢下，D1 多空預測分數觸發買進的百分比（Bear 固定 99% 實質空手）。"),
        "regime_bull_trend":   ("牛市判定門檻",   "",    "大盤滾動均日報酬高於此值判定為 Bull；值越小越容易進入牛市模式。"),
        "regime_bear_trend":   ("空頭判定門檻",   "",    "大盤滾動均日報酬低於此值判定為 Bear；其餘區間為 Sideways。"),
        "regime_bull_pos":     ("牛市持股上限",   " 檔", "Bull 市況下的最大持股檔數（選擇性曝險，非強制平倉）。"),
        "regime_sideways_pos": ("橫盤持股上限",   " 檔", "Sideways 市況下的最大持股檔數（降曝險化解「滿倉必爆」）。"),
        "regime_bear_pos":     ("空頭持股上限",   " 檔", "Bear 市況下的最大持股檔數（極低曝險）。"),
        "panic_ma5":           ("避險門檻",       "",    "大盤 5 日平均回報低於此值觸發避險紅燈（全市況生效）。"),
        "panic_breadth":       ("避險門檻",       "",    "全市場上漲比例低於此值觸發避險紅燈（僅 Sideways/Bear 生效，窄牛市豁免）。"),
        "markup_pct":          ("掛單折溢價幅",   "%",   "掛單折溢價比例，負數代表折價掛低等拉回買進（成交率較低）。"),
    }
    _param_keys = [k for k in PARAM_DESC if k in mode_a_p or k in mode_b_p]
    _param_keys += [k for k in list(mode_a_p) + list(mode_b_p)
                    if k not in PARAM_DESC and k not in _param_keys]
    _rows = []
    for _k in _param_keys:
        _label, _suffix, _desc = PARAM_DESC.get(_k, (_k, "", "—"))
        _rows.append(f"| **{_label} (`{_k}`)** | `{fmt_param_val(mode_a_p.get(_k), _suffix)}` | "
                     f"`{fmt_param_val(mode_b_p.get(_k), _suffix)}` | {fmt_stab(_k)} | {_desc} |")
    param_rows_md = "\n".join(_rows) if _rows else "| — | — | — | — | 尚無參數資料 |"

    date_info = res.get("date_info", {})
    _cutoff      = date_info.get("mode_a_cutoff",   "2025-08-01")
    _oos_start   = date_info.get("mode_a_oos_start", "2025-08-02")
    _latest      = date_info.get("latest_date",      "N/A")

    # 潔淨 OOS 風控泛化驗證 (問題 6)：凍結參數於雙模型下的未見區間表現夾收
    oos_ra = res["mode_b"].get("oos_val_return_modelA")
    oos_ma = res["mode_b"].get("oos_val_mdd_modelA")
    oos_rb = res["mode_b"].get("oos_val_return_modelB")
    oos_mb = res["mode_b"].get("oos_val_mdd_modelB")
    oos_section_md = ""
    if oos_ra is not None or oos_rb is not None:
        oos_section_md = f"""
---

## 🧪 潔淨樣本外 (OOS) 風控參數泛化驗證 (修復問題 6)

> 風控參數凍結於 **{_cfg.TRADING_OPT_START_DATE} ~ {_cutoff}** 優化（未見 OOS 牛市），再以同一組凍結參數回測未見區間 **{_oos_start} ~ {_latest}**。兩次回測共用同一組凍結參數，僅替換預測大腦：**Model A = 下界**（對測試期無 lookahead，但模型凍結於 {_cutoff} 會退化）、**Model B = 上界**（含最新訓練無退化，但對測試期有 lookahead）。
>
> ⚠️ **注意：本表下界與主表模式 A 數字可能不同。** 兩者的風控參數來自相同設定（Walk-Forward, {_cfg.TRADING_OPT_START_DATE} ~ {_cutoff}）的兩次獨立優化，差距僅反映 Optuna 搜尋隨機性。

| 指標 | 🔻 下界 (Model A, 凍結於 {_cutoff}) | 🔺 上界 (Model B, 含最新訓練) | 對照：mode B 全週期 (樣本內) |
| :--- | :--- | :--- | :--- |
| **回測區間** | {_oos_start} ~ {_latest} (未見) | {_oos_start} ~ {_latest} (未見) | {_cfg.TRADING_OPT_START_DATE} ~ {_latest} (樣本內) |
| **累計報酬率 (%)** | `{fmt_pct(oos_ra)}` | `{fmt_pct(oos_rb)}` | `{fmt_pct(res["mode_b"].get("full_return"))}` |
| **最大回撤 MDD (%)** | `{fmt_mdd(oos_ma)}` | `{fmt_mdd(oos_mb)}` | `{fmt_mdd(res["mode_b"].get("full_mdd"))}` |
| **Calmar 比率** | `{fmt_calmar(oos_ra, oos_ma)}` | `{fmt_calmar(oos_rb, oos_mb)}` | `{fmt_calmar(res["mode_b"].get("full_return"), res["mode_b"].get("full_mdd"))}` |

*判讀：若**下界 (Model A)** 報酬仍為正且 MDD 受控，代表凍結風控參數本身具泛化力，mode B 樣本內高報酬非純粹過擬合；若下界顯著轉負，代表風控參數對 OOS 牛市無泛化力，實盤須打折看待。若上界反而差於下界，屬正常現象：Model B 的訊號針對牛市校準，套上保守型凍結風控參數易在正常波動中被洗出，並非模型較差，而是模型與參數的市況錯配。本驗證僅檢驗風控參數泛化，模型 lookahead 屬另一獨立議題。*
"""

    cand_ret = res["mode_b"].get("cmp_candidate_oos_return")
    cand_mdd = res["mode_b"].get("cmp_candidate_oos_mdd")
    inc_ret = res["mode_b"].get("cmp_incumbent_oos_return")
    inc_mdd = res["mode_b"].get("cmp_incumbent_oos_mdd")
    incumbent_section_md = ""
    if res["mode_b"].get("cmp_identical"):
        incumbent_section_md = """
---

## ⚖️ 候選 (mode_b) vs 現行 (incumbent) 潔淨 OOS 回測比較

**結論：本輪沒有候選可比，不給部署建議。** 候選 `best_trading_params_mode_b.json` 與執行前已部署的 `best_trading_params.json` 的 `best_params` 完全相同（常見於 `--skip_optuna` 沿用既有參數），兩邊回測必然一模一樣，故本輪跳過此比較。要評估新的候選參數，須不加 `--skip_optuna` 重新優化，或用 `scripts/validate_candidate_params.py` 對乾淨對照組做多起點檢定。
"""
    elif inc_ret is not None or inc_mdd is not None:
        # 部署判準對齊 CLAUDE.md §4.5 #4：報酬與回撤**雙贏**才算勝出。
        # 舊版只判 cand_ret > inc_ret，會在「報酬贏、回撤爆掉」時照樣寫出「建議部署」，
        # 與 §4.5 #2（不可用拉高回撤換報酬）及 scripts/validate_candidate_params.py 的判準衝突。
        # 註：cmp_*_oos_mdd 由 parse_sim_output 取絕對值幅度（正值），故數字越小越好。
        if None not in (cand_ret, inc_ret, cand_mdd, inc_mdd):
            _win_ret = cand_ret > inc_ret
            _win_mdd = cand_mdd <= inc_mdd
            _cmp = (f"報酬 `{fmt_pct(cand_ret)}` vs 現行 `{fmt_pct(inc_ret)}`、"
                    f"MDD `{fmt_mdd(cand_mdd)}` vs 現行 `{fmt_mdd(inc_mdd)}`")
            if _win_ret and _win_mdd:
                verdict = (f"潔淨 OOS 區間候選 (mode_b) {_cmp}，報酬與回撤**雙贏**，"
                           f"**建議部署**：將 `best_trading_params_mode_b.json` 複製覆蓋為 `best_trading_params.json`。")
            elif not _win_ret and not _win_mdd:
                verdict = (f"潔淨 OOS 區間候選 (mode_b) {_cmp}，報酬與回撤**雙輸**，"
                           f"**不建議部署**，維持現行 `best_trading_params.json` 不變。")
            else:
                _side = "報酬贏但回撤劣化" if _win_ret else "回撤贏但報酬劣化"
                verdict = (f"潔淨 OOS 區間候選 (mode_b) {_cmp}，{_side}，**未達雙贏**（CLAUDE.md §4.5 #4），"
                           f"**不建議部署**，維持現行 `best_trading_params.json` 不變。"
                           f"（參考 Calmar：候選 `{fmt_calmar(cand_ret, cand_mdd)}` vs 現行 "
                           f"`{fmt_calmar(inc_ret, inc_mdd)}`；Calmar 較優不足以推翻雙贏判準，"
                           f"要改判須先補多起點驗證，見 scripts/EXPERIMENTS_PENDING.md 方法論鐵律 #1）")
        elif cand_ret is not None and inc_ret is not None:
            verdict = (f"**MDD 解析失敗，判準降級為僅比報酬，不符 §4.5 #4 雙贏判準、不可據以部署**："
                       f"候選 `{fmt_pct(cand_ret)}` vs 現行 `{fmt_pct(inc_ret)}`。"
                       f"請檢查 trading_sim.py 輸出後重跑本節。")
        else:
            verdict = "資料不完整，無法判定。"
        incumbent_section_md = f"""
---

## ⚖️ 候選 (mode_b) vs 現行 (incumbent) 潔淨 OOS 回測比較

> **為何用潔淨 OOS 而非全週期**：`trading_sim.py` 以單一靜態模型全區間預測（無 walk-forward 重訓），而 Model B 的訓練集涵蓋回測期前約 70%，全週期回測前段屬樣本內、報酬受 lookahead 灌水，且會**系統性偏袒「越激進越撈假錢」的寬鬆參數**，使部署比較失真。故本比較僅在 Model B 的保留 OOS 視窗 **{_oos_start} ~ {_latest}** 上跑，兩邊同用 Model B、同區間，唯一差異是風控參數：**候選**＝本輪剛優化的 `best_trading_params_mode_b.json`；**現行**＝執行前已部署的 `best_trading_params.json`。
>
> ⚠️ Model B 對此 OOS 段仍屬「上界」（含最新訓練），絕對數字偏樂觀；但兩邊共用同一模型，**相對排名可信**，足以作為部署決策依據。
>
> ⚠️ **本視窗只排除「模型」的 lookahead，未排除「風控參數」的 lookahead**（守門 3/3）：模式 B 的風控調參區間為 `TRADING_OPT_START_DATE ~ {_latest}`（見 B6，`-e` 帶最新資料日），**完整涵蓋本 OOS 視窗**；現行參數若同樣由模式 B 產出亦然。也就是說兩邊都在各自的樣本內被評分，上一段所說「系統性偏袒越激進越撈假錢的寬鬆參數」在參數層級並未被排除。本節能回答的是「同樣看過這段資料的兩組參數誰表現好」，**不等同前瞻泛化力**。要取得參數層級的乾淨對照，對照方的調參終點須早於本視窗起點（`scripts/validate_candidate_params.py` 會依參數檔的 `date_range` 自動檢查並在重疊時拒絕給出部署建議）。

| 指標 (潔淨 OOS {_oos_start} ~ {_latest}) | 🆕 候選 (mode_b) | 🔵 現行 (incumbent，執行前已部署) |
| :--- | :--- | :--- |
| **累計報酬率 (%)** | `{fmt_pct(cand_ret)}` | `{fmt_pct(inc_ret)}` |
| **最大回撤 MDD (%)** | `{fmt_mdd(cand_mdd)}` | `{fmt_mdd(inc_mdd)}` |
| **Calmar 比率** | `{fmt_calmar(cand_ret, cand_mdd)}` | `{fmt_calmar(inc_ret, inc_mdd)}` |

**結論：** {verdict}
"""

    shap_table = res["mode_a"].get("shap_drift_table", "")
    shap_section_md = ""
    if shap_table:
        shap_section_md = f"""
---

## 🔍 OOS 特徵 SHAP 漂移診斷 (Top 5 Features)

| 特徵名稱 | Gain% | IS_SHAP_A | OOS_SHAP_A | OOS_SHAP_M | Drift(Mean) |
| :--- | :---: | :---: | :---: | :---: | :---: |
{shap_table}

*註：當 Drift(Mean) 正負號發生反轉時，說明特徵作用方向改變（Regime Shift）。*
"""

    report_content = f"""# 🇹🇼 台灣股市量化交易系統 ─ 模式 A 與 模式 B 雙階段自動化實驗報告

本報告由自動化實驗腳本 `run_workflow_experiment.py` 於 {time.strftime('%Y-%m-%d %H:%M:%S')} 自動生成。本實驗旨在對比研發研究（模式 A）與實盤生產（模式 B）的表現，並提供風控參數對比。

---

## 📋 實驗設定 (Experiment Configurations)

*   **因子最佳化搜尋設定 (Factor Search)**：最大輪數: `{args_info["factor_trials"]}` 輪 | 早停設定: `{args_info["factor_early_stopping"]}` 輪
*   **風控最佳化搜尋設定 (Trading Search)**：最大輪數: `{args_info["trading_trials"]}` 輪 | 早停設定: `{args_info["trading_early_stopping"]}` 輪
*   **模擬初始資金 (Capital)**：`{args_info["capital"]:,}` 元
*   **模式 A 執行因子優化**：`{"否 (沿用歷史因子)" if args_info["skip_factor_opt"] else "是"}`
*   **跳過 Optuna 最佳化**：`{"是 (沿用既有參數)" if args_info.get("skip_optuna") else "否"}`

---

## 📊 關鍵績效指標對比 (Key Metrics)

| 指標 / 模式 | 🟢 模式 A (研究模式 - 乾淨樣本外) | 🔵 模式 B (實盤模式 - 全數據包含牛市) |
| :--- | :--- | :--- |
| **訓練與測試分界** | 截斷於 {_cutoff} (樣本外測試) | `None` (每日滾動重訓至最新) |
| **最優時間衰減 (Lambda)** | `{res.get("best_lambda", "未完成")}` | 沿用模式 A 最優值 |
| **樣本內 (IS) 因子 RankIC** | `{res["mode_a"].get("is_rankic", "未完成")}` | 沿用模式 A 因子 |
| **樣本外 (OOS) 牛市 RankIC**| `{res["mode_a"].get("oos_bull_rankic", "未完成")}` | N/A (模型已納入牛市訓練) |
| **OOS 弱動能組 (ret1 <= 2%) RankIC**| `{res["mode_a"].get("weak_mom_ic", "未完成")}` | N/A |
| **OOS 強動能組 (ret1 > 2%) RankIC**| `{res["mode_a"].get("strong_mom_ic", "未完成")}` | N/A |
| **回測測試區間** | {_oos_start} ~ {_latest} (樣本外) | {_cfg.TRADING_OPT_START_DATE} ~ {_latest} (全週期) |
| **回測累計報酬率 (%)** | `{fmt_pct(res["mode_a"].get("oos_return"))}` | `{fmt_pct(res["mode_b"].get("full_return"))}` |
| **回測最大回撤 MDD (%)** | `{fmt_mdd(res["mode_a"].get("oos_mdd"))}` | `{fmt_mdd(res["mode_b"].get("full_mdd"))}` |
| **Calmar 比率 (報酬/MDD)** | `{fmt_calmar(res["mode_a"].get("oos_return"), res["mode_a"].get("oos_mdd"))}` | `{fmt_calmar(res["mode_b"].get("full_return"), res["mode_b"].get("full_mdd"))}` |

*註：模式 A 的回測區間屬於完全未見過的樣本外 (OOS) 測試集，代表策略在全新超級牛市下的防禦與獲利能力。模式 B 的回測區間為包含牛市與熊市的全週期回測，展現策略的長線穩健性。*
{oos_section_md}{incumbent_section_md}{shap_section_md}
---

## ⚙️ 最佳化風控策略參數對比 (Optimized Trading Params)

本部分對比 Walk-Forward 在兩種模式下搜尋出的最佳交易參數。**模式 A 採普通中位數（各窗口均等），模式 B 採 recency_weight=2 加權中位數（最新窗口權重是最舊窗口的 8 倍），以反映 2026 牛市的當前市況。**

| 風控參數 | 🟢 模式 A (未見過牛市的最佳化) | 🔵 模式 B (包含牛市的最佳化) | Walk-Forward 穩定性 (A / B) | 參數說明 |
| :--- | :--- | :--- | :--- | :--- |
{param_rows_md}

*本表僅列 Optuna 實際搜尋的參數。`sell_threshold` / `ts_activation` / `ts_pullback` / `min_hold_days` 已移出搜尋空間，部署時由 `config.REGIME_EXIT_PARAMS` 依市況覆蓋；`stop_loss` 亦已移出，由 ATR 動態停損（`ATR_STOP_MULTIPLIER × atr18_pct`）接管。這些參數不隨本實驗變動，故不列入對比。*

### 💡 研究員核心分析與結論：
1. **為什麼模式 A 與模式 B 的最優風控參數存在差異？**
   * 模式 A 優化時，Optuna 看不到 {_cutoff} 之後的大牛市，因此優化出的風控參數更傾向**「防守震盪與熊市」**：買入門檻偏保守、regime 判定門檻偏嚴、各市況持股檔數偏低。
   * 模式 B 將 OOS 牛市納入優化視野，且採 recency 加權，故參數普遍偏多頭校準：`panic_breadth` 紅燈更寬容、`regime_bull_trend` 更容易判定為 Bull、`regime_*_pos` 曝險上調，以在趨勢行情中維持部位、捕捉肥尾。**代價是市況一旦反轉，這組參數會比模式 A 更痛**。
2. **穩定性怎麼讀：**
   * 「❌ 不穩定」代表該參數在 4 個 Walk-Forward 窗口間跳動劇烈（CV 高），部署值多半只反映最新窗口的市況，**不是穩健均值**；搭配各參數檔內的 `values` / `median` / `deployed` 一起看。
   * 若某參數的 `deployed` 貼死 `config.TRADING_PARAM_BOUNDS` 的邊界，代表搜尋空間可能限縮了最優解，應考慮放寬邊界後重跑。
3. **部署決策：**
   * 一律以上方「候選 vs 現行潔淨 OOS 回測比較」的結論為準，**不要因為模式 B 全週期報酬亮眼就直接部署**——全週期前段屬樣本內、受 lookahead 灌水，會系統性偏袒寬鬆參數。
   * 實盤預測大腦固定用**模式 B 訓練的最新模型**（擁有最新特徵）；風控參數則視上述把關結論決定是否更新。
   * 本腳本收尾會將 `best_trading_params.json` **還原成執行前的現行參數**，故判定「建議部署」時仍需手動複製 `best_trading_params_mode_b.json` 覆蓋之，方才生效。

---
"""
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_content)
    print(f"  [進度更新] 實驗分析報告已寫入: {report_path}")


def save_progress(results):
    """保存當前實驗進度 JSON 並重新生成 Markdown 報告"""
    report_dir = os.path.join(BASE_DIR, "reports")
    os.makedirs(report_dir, exist_ok=True)
    
    # 1. 寫入 JSON 檔
    progress_json_path = os.path.join(report_dir, "workflow_experiment_results.json")
    try:
        # 原子寫入：避免中斷時留下截斷的 checkpoint JSON，否則下次續傳會讀到壞檔。
        tmp_path = progress_json_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, progress_json_path)
        print(f"  [進度更新] 實驗結果 JSON 已存檔: {progress_json_path}")
    except Exception as e:
        print(f"  [警告] 儲存進度 JSON 失敗: {e}")
        
    # 2. 寫入 Markdown 報告
    write_experiment_report(results)


def main():
    parser = argparse.ArgumentParser(description="模式 A & 模式 B 自動化量化工作流實驗器")
    parser.add_argument("-f", "--factor_trials", type=int, default=FACTOR_TRIALS, help="因子調參最大搜尋輪數")
    parser.add_argument("-fe", "--factor_early_stopping", type=str, default=str(FACTOR_EARLY_STOPPING), help="因子調參早停輪數 (None 代表不啟用)")
    parser.add_argument("-t", "--trading_trials", type=int, default=TRADING_TRIALS, help="風控調參最大搜尋輪數")
    parser.add_argument("-te", "--trading_early_stopping", type=str, default=str(TRADING_EARLY_STOPPING), help="風控調參早停輪數 (None 代表不啟用)")
    parser.add_argument("-c", "--capital", type=int, default=CAPITAL, help="回測與優化的初始資金")
    parser.add_argument("--skip_factor_opt", action="store_true", help="模式 A 跳過因子優化，直接沿用現有 best_factors.json")
    parser.add_argument("--fresh", action="store_true", help="強制重新執行所有步驟，忽略現有的 checkpoint 與中間 JSON 檔")
    parser.add_argument("--skip_optuna", action="store_true",
                        help="跳過所有 Optuna 貝葉斯最佳化（因子調參 + 模式 A/B 風控調參），"
                             "但強制重算其他所有步驟（特徵、模型、Time Decay、診斷、模擬、推理）。"
                             "適用於每周例行更新：僅一周新資料時，Optuna 最佳化差異不大，可沿用既有參數以大幅縮短執行時間。")
    args = parser.parse_args()

    # --skip_optuna 隱含 --skip_factor_opt 與類似 --fresh 的行為（但排除 Optuna 步驟）
    if args.skip_optuna:
        args.skip_factor_opt = True
    
    # 參數標準化 (處理 'None')
    fact_es_str = format_val_for_config(args.factor_early_stopping)
    trad_es_str = format_val_for_config(args.trading_early_stopping)

    optuna_jobs = 1
    try:
        if os.path.exists(CONFIG_PATH):
            with open(CONFIG_PATH, "r", encoding="utf-8") as _f:
                _content = _f.read()
            _m = re.search(r'OPTUNA_N_JOBS\s*=\s*(-?\d+)', _content)
            if _m:
                optuna_jobs = int(_m.group(1))
    except Exception:
        pass

    # ── 0. 動態推算所有回測日期 ─────────────────────────────────────────────
    from datetime import datetime as _dt, timedelta as _td
    latest_date      = get_latest_data_date()                              # 最新資料日 (自動偵測)
    cutoff_dt        = _dt.strptime(MODE_A_CUTOFF_DATE, "%Y%m%d")
    mode_a_cutoff_str = cutoff_dt.strftime("%Y-%m-%d")                    # 例：2025-08-01
    mode_a_oos_start  = (cutoff_dt + _td(days=1)).strftime("%Y-%m-%d")   # 例：2025-08-02

    print("=" * 80)
    print("   🚀 台灣股市量化交易系統 ─ 模式 A 與 模式 B 雙階段自動化實驗控制台 🚀")
    print("=" * 80)
    print(f"  * 因子調參 (Factor) : 最大 {args.factor_trials} 輪 | 早停門檻: {fact_es_str} 輪")
    print(f"  * 風控調參 (Trading): 最大 {args.trading_trials} 輪 | 早停門檻: {trad_es_str} 輪")
    print(f"  * 初始模擬資金 (Capital)         : {args.capital:,} 元")
    print(f"  * 模式 A 截斷日期 (BACKTEST_DATE): {mode_a_cutoff_str}")
    print(f"  * 最新資料日期 (自動偵測)        : {latest_date}")
    print(f"  * 模式 A 執行因子最佳化          : {'否 (沿用現有)' if args.skip_factor_opt else '是'}")
    print(f"  * 跳過所有 Optuna 最佳化         : {'是 (沿用既有參數，僅重算特徵/模型/模擬)' if args.skip_optuna else '否'}")
    print(f"  * 續傳 / 復原機制啟動           : {'否 (強制重新執行)' if args.fresh else '是 (優先讀取 Checkpoints)'}")
    print("=" * 80)
    
    # ── 0.5 執行鎖：與 Auto_RUN.py 互斥（見 scripts/utils.acquire_run_lock）──────────
    # 本流程會在執行中改寫 config.py、切換 models/、重建特徵檔；Auto_RUN 若同時執行，會拿實驗中途的
    # 設定與模型產出正式預測。取鎖必須在任何改寫之前；atexit 涵蓋正常結束、例外與 Ctrl+C。
    import atexit
    from scripts.utils import acquire_run_lock, release_run_lock, start_run_lock_heartbeat
    if not acquire_run_lock("run_workflow_experiment"):
        sys.exit(1)
    atexit.register(release_run_lock)
    start_run_lock_heartbeat()   # 一輪可達 7~14 小時，超過鎖的殘留判定門檻，須定期更新鎖檔時間

    # ── 1. 安全備份 ────────────────────────────────────────────────────────
    print("\n[步驟 1/4] 安全備份設定與資料檔...")
    
    # 檢查是否有上次殘留的備份，有的話先還原，避免覆蓋正確的備份
    if os.path.exists(CONFIG_BAK):
        print("  [還原] 偵測到上次中斷留下的 config.py.workflow.bak，正在自動還原原始設定檔...")
        shutil.copy2(CONFIG_BAK, CONFIG_PATH)
        
    if os.path.exists(BEST_FACTORS_BAK):
        print("  [還原] 偵測到上次中斷留下的 best_factors.json.workflow.bak，正在自動還原...")
        shutil.copy2(BEST_FACTORS_BAK, BEST_FACTORS_PATH)
        
    if os.path.exists(BEST_TRADING_PARAMS_BAK):
        print("  [還原] 偵測到上次中斷留下的 best_trading_params.json.workflow.bak，正在自動還原...")
        shutil.copy2(BEST_TRADING_PARAMS_BAK, BEST_TRADING_PARAMS_PATH)

    # 現在可以安全進行備份 (原子寫入，避免磁碟滿時留下截斷的 .workflow.bak)
    if os.path.exists(CONFIG_PATH):
        _atomic_copy(CONFIG_PATH, CONFIG_BAK)
        print(f"  已備份 config.py -> config.py.workflow.bak")
    else:
        print("[嚴重錯誤] 找不到 config.py！")
        sys.exit(1)

    backup_factors_exists = False
    if os.path.exists(BEST_FACTORS_PATH):
        _atomic_copy(BEST_FACTORS_PATH, BEST_FACTORS_BAK)
        backup_factors_exists = True
        print(f"  已備份 best_factors.json -> best_factors.json.workflow.bak")

    backup_trading_exists = False
    if os.path.exists(BEST_TRADING_PARAMS_PATH):
        _atomic_copy(BEST_TRADING_PARAMS_PATH, BEST_TRADING_PARAMS_BAK)
        backup_trading_exists = True
        print(f"  已備份 best_trading_params.json -> best_trading_params.json.workflow.bak")

    # 生產模型與特徵檔快照（見 snapshot_pre_run_state）。與上方 .workflow.bak 同一慣例：
    # 殘留快照代表上次被強制中止、finally 沒跑到，models/ 可能停在實驗中途 → 先還原再重新快照。
    if restore_pre_run_state():
        print("  [還原] 偵測到上次中斷留下的執行前快照，已還原 models/ 與特徵檔...")
    snapshot_pre_run_state()
    print(f"  已快照 models/ 與特徵檔 -> {os.path.relpath(PRE_RUN_SNAPSHOT_DIR, BASE_DIR)}"
          f"（模型指紋 {models_fingerprint()}）")

    # 用於收集報告的字典
    results = {
        "args": {
            "factor_trials": args.factor_trials,
            "factor_early_stopping": fact_es_str,
            "trading_trials": args.trading_trials,
            "trading_early_stopping": trad_es_str,
            "capital": args.capital,
            "skip_factor_opt": args.skip_factor_opt,
            "skip_optuna": args.skip_optuna
        },
        "date_info": {
            "mode_a_cutoff": mode_a_cutoff_str,
            "mode_a_oos_start": mode_a_oos_start,
            "latest_date": latest_date
        },
        "mode_a": {},
        "mode_b": {}
    }
    
    # ── 1.1 讀取現有實驗進度 ──────────────────────────────────────────────
    progress_json_path = os.path.join(BASE_DIR, "reports", "workflow_experiment_results.json")
    if os.path.exists(progress_json_path) and not args.fresh and not args.skip_optuna:
        print(f"\n[續傳/復原] 偵測到已有實驗進度檔 {progress_json_path}，正在載入上次進度...")
        try:
            with open(progress_json_path, "r", encoding="utf-8") as f:
                loaded_results = json.load(f)
                # 合併 args_info 以外的進度
                if "mode_a" in loaded_results:
                    results["mode_a"] = loaded_results["mode_a"]
                if "mode_b" in loaded_results:
                    results["mode_b"] = loaded_results["mode_b"]
                if "best_lambda" in loaded_results:
                    results["best_lambda"] = loaded_results["best_lambda"]
                print("  已載入的進度數據:")
                print(f"    模式 A 已完成: {list(results['mode_a'].keys())}")
                print(f"    模式 B 已完成: {list(results['mode_b'].keys())}")
                if "best_lambda" in results:
                    print(f"    最優時間衰減 Lambda: {results['best_lambda']}")
        except Exception as e:
            print(f"  [警告] 讀取進度檔失敗: {e}，將從頭開始執行。")

    try:
        # ── 2. 模式 A 流程 (研究與策略驗證期) ──────────────────────────────────
        print("\n" + "=" * 80)
        print("   🟢 進入 [模式 A]：研究與策略驗證期 (截斷日期: 2025-08-01)")
        print("=" * 80)
        
        # A1. 更新 config 變數以符合因子優化配置
        update_config_var("BACKTEST_DATE", f'"{MODE_A_CUTOFF_DATE}"')
        update_config_var("RUN_OPTIMIZATION", "True" if not args.skip_factor_opt else "False")
        update_config_var("OPTIMIZATION_TRIALS", str(args.factor_trials))
        update_config_var("EARLY_STOPPING_ROUNDS", fact_es_str)
        
        # Checkpoint: 檢查是否已有備份的最佳因子
        factor_mode_a_saved = os.path.join(BASE_DIR, "configs", "best_factors_mode_a.json")
        has_checkpoint_factor = os.path.exists(factor_mode_a_saved) and not args.fresh
        # --skip_optuna：因子不重跑，但必須有既有因子可沿用
        if args.skip_optuna:
            has_checkpoint_factor = True
            if not os.path.exists(factor_mode_a_saved) and not os.path.exists(BEST_FACTORS_PATH):
                raise RuntimeError(
                    "--skip_optuna 需要沿用既有因子，但找不到 best_factors_mode_a.json 或 best_factors.json！"
                    "請先正常執行一次（不加 --skip_optuna）以建立基準因子。")
        
        if has_checkpoint_factor:
            print(f"\n[續傳/復原] 偵測到已存在的模式 A 最佳因子檔 {factor_mode_a_saved}，直接載入並跳過優化...")
            if os.path.exists(factor_mode_a_saved):
                shutil.copy2(factor_mode_a_saved, BEST_FACTORS_PATH)
        else:
            # A2. 如果不沿用因子，先移開現有的 best_factors.json，讓 Optuna 重頭搜尋
            if not args.skip_factor_opt:
                if os.path.exists(BEST_FACTORS_PATH):
                    os.remove(BEST_FACTORS_PATH)
                    print("  已暫時移除 best_factors.json，以便進行全新的模式 A 因子搜尋")
                
                # A3. 因子優化
                run_cmd([sys.executable, "auto_pipeline.py", "-s", "o"], "模式 A：因子技術指標最佳化")
                if os.path.exists(BEST_FACTORS_PATH):
                    shutil.copy2(BEST_FACTORS_PATH, factor_mode_a_saved)
                    print(f"  已將模式 A 最佳因子另存至 best_factors_mode_a.json")
            else:
                print("  [設定] 跳過模式 A 因子優化 (沿用現有因子)")
                if os.path.exists(BEST_FACTORS_PATH):
                    shutil.copy2(BEST_FACTORS_PATH, factor_mode_a_saved)

        # A4 & A5 & A5.1. 訓練模型 A & 訊號診斷
        stability_summary_path = os.path.join(BASE_DIR, "reports", "mode_a_regime_stability_report.txt")
        # --skip_optuna 時，特徵/模型/診斷全部強制重算（不讀取 checkpoint）
        has_checkpoint_stability = os.path.exists(stability_summary_path) and not args.fresh and not args.skip_optuna
        
        if has_checkpoint_stability:
            with open(stability_summary_path, "r", encoding="utf-8") as rf:
                stability_summary = rf.read()
            if "All" not in stability_summary or "7. SHAP" not in stability_summary:
                print("  [提示] 偵測到舊版診斷報告（缺少 'All' 或 '7. SHAP' 行），將重新執行模型 A 訓練與診斷...")
                has_checkpoint_stability = False
                
        if has_checkpoint_stability:
            print(f"\n[續傳/復原] 偵測到已存在的模式 A 診斷報告，將直接讀取並跳過模型 A 訓練與診斷...")
            restore_models(".mode_a")
        else:
            # A3.2. 重建特徵矩陣
            run_cmd([sys.executable, "auto_pipeline.py", "-s", "f"], "模式 A：重建特徵矩陣 (截斷 2025-08-01)")
            
            # Phase 1 Step 2: Time Decay Grid Search
            print("\n>>> 正在進行 Time Decay 網格搜尋實驗 (Step 2)...")
            lambdas = [0.0, 0.001, 0.002, 0.003, 0.005]
            best_lambda = None
            best_ic = None
            grid_results = {}
            
            for l_val in lambdas:
                print(f"\n[衰減網格測試] 正在測試 Lambda = {l_val}...")
                update_config_var("DEFAULT_DECAY_LAMBDA", str(l_val))
                
                # 訓練模型
                run_cmd([sys.executable, "auto_pipeline.py", "-s", "t"], f"訓練 LightGBM 模型 (Lambda={l_val})")
                
                # 診斷 OOS 訊號
                stdout_diag, _ = run_cmd([sys.executable, "scripts/analyze_regime_stability.py", "--silent"], f"診斷 OOS 訊號 (Lambda={l_val})")
                
                # 從 stdout 中解析 RankIC
                ic_match = re.search(r"OOS\s*\|\s*All\s*\|\s*\d+\s*\|\s*([+-]?\d+\.?\d*)", stdout_diag)
                ic_val = float(ic_match.group(1)) if ic_match else None
                
                # 解析 Top 1% Alpha
                alpha_match = re.search(r"Top 1%  平均報酬: [+-]?\d+\.?\d*% \| 超額 Alpha:\s*([+-]?\d+\.?\d*)", stdout_diag)
                alpha_val = float(alpha_match.group(1)) if alpha_match else 0.0
                
                # 解析 LS Spread
                spread_match = re.search(r"OOS\s*\|\s*All\s*\|\s*\d+\s*\|\s*[+-]?\d+\.?\d*\s*\|\s*([+-]?\d+\.?\d*)%", stdout_diag)
                spread_val = float(spread_match.group(1)) if spread_match else 0.0
                
                if ic_val is not None:
                    print(f"  -> 結果: OOS RankIC = {ic_val:+.4f} | Top1 Alpha = {alpha_val:+.3f}% | LS Spread = {spread_val:+.3f}%")
                    grid_results[l_val] = (ic_val, alpha_val, spread_val)
                    if best_ic is None or ic_val > best_ic:
                        best_ic = ic_val
                        best_lambda = l_val
                else:
                    print(f"  -> [警告] 無法解析 Lambda = {l_val} 的 OOS RankIC")
                    grid_results[l_val] = ("解析失敗", alpha_val, spread_val)
            
            if best_lambda is None:
                raise RuntimeError("Time Decay 網格搜尋中所有 Lambda 的 OOS RankIC 解析均失敗，無法決定最佳 Lambda！請檢查 scripts/analyze_regime_stability.py 的輸出格式是否變動。")
            
            print(f"\n[網格搜尋完成] 最佳時間衰減係數: Lambda = {best_lambda} (OOS RankIC = {best_ic:+.4f})")
            print("各參數對比:")
            for lv, res_tuple in grid_results.items():
                if len(res_tuple) == 3:
                    ic, al, sp = res_tuple
                    if isinstance(ic, float):
                        print(f"  Lambda = {lv:<5} | RankIC = {ic:+.4f} | Alpha = {al:+.3f}% | Spread = {sp:+.3f}%")
                    else:
                        print(f"  Lambda = {lv:<5} | RankIC = {ic} | Alpha = {al:+.3f}% | Spread = {sp:+.3f}%")
                
            results["best_lambda"] = best_lambda
            
            # 將最優 Lambda 寫入 config.py
            update_config_var("DEFAULT_DECAY_LAMBDA", str(best_lambda))
            
            # 以最佳 Lambda 重新訓練最終模型 A
            run_cmd([sys.executable, "auto_pipeline.py", "-s", "t"], f"以最佳 Lambda={best_lambda} 重新訓練最終模型 A")
            
            # 跑最終的診斷報告 (直接輸出到 mode_a_regime_stability_report.txt)
            run_cmd([sys.executable, "scripts/analyze_regime_stability.py", "--output", stability_summary_path], "生成最終模式 A 診斷報告")
            
            backup_models(".mode_a")
            
            stability_summary = "找不到報告"
            if os.path.exists(stability_summary_path):
                with open(stability_summary_path, "r", encoding="utf-8") as rf:
                    stability_summary = rf.read()
        
        # 解析關鍵 RankIC 指標與 SHAP 表
        ic_is_all = re.search(r"IS\s*\|\s*All\s*\|\s*\d+\s*\|\s*([+-]?\d+\.?\d*)", stability_summary)
        ic_oos_bull = re.search(r"OOS\s*\|\s*Bull\s*\|\s*\d+\s*\|\s*([+-]?\d+\.?\d*)", stability_summary)
        ic_weak_mom = re.search(r"弱動能組.*平均 RankIC:\s*([+-]?\d+\.?\d*)", stability_summary)
        ic_strong_mom = re.search(r"強動能組.*平均 RankIC:\s*([+-]?\d+\.?\d*)", stability_summary)
        
        results["mode_a"]["is_rankic"] = ic_is_all.group(1) if ic_is_all else "N/A"
        results["mode_a"]["oos_bull_rankic"] = ic_oos_bull.group(1) if ic_oos_bull else "N/A"
        results["mode_a"]["weak_mom_ic"] = ic_weak_mom.group(1) if ic_weak_mom else "N/A"
        results["mode_a"]["strong_mom_ic"] = ic_strong_mom.group(1) if ic_strong_mom else "N/A"
        
        # 解析 Section 7 SHAP Drift table
        shap_drift_section = re.search(r"7\. SHAP 與特徵重要性漂移.*?\n-+\n(.*?)\n-+\n診斷指引", stability_summary, re.DOTALL)
        shap_drift_lines = []
        if shap_drift_section:
            lines = shap_drift_section.group(1).strip().split('\n')
            for l in lines:
                if '|' not in l:
                    continue
                parts = [p.strip() for p in l.split('|')]
                # 排除標題行與分界線
                if len(parts) >= 8 and "特徵名稱" not in parts[0] and "feature" not in parts[0].lower():
                    shap_drift_lines.append(f"| {parts[0]} | {parts[1]} | {parts[3]} | {parts[4]} | {parts[6]} | {parts[7]} |")
                    if len(shap_drift_lines) >= 5:
                        break
        
        results["mode_a"]["shap_drift_table"] = "\n".join(shap_drift_lines) if shap_drift_lines else ""
        save_progress(results)
        
        # A8. 執行風控參數最佳化
        trading_mode_a_saved = os.path.join(BASE_DIR, "configs", "best_trading_params_mode_a.json")
        opt_cmd_a = [
            sys.executable, "scripts/optimize_trading_params.py",
            "-t", str(args.trading_trials),
            "-s", _cfg.TRADING_OPT_START_DATE,
            "-e", mode_a_cutoff_str,
            "-c", str(args.capital),
            "-j", str(optuna_jobs),
            "-wf",
            "--regime",
            # 實驗流水線依賴「跑完從 best_trading_params.json 撈結果另存」，故直接寫部署檔
            "--deploy"
        ]
        expected_sig_a = compute_opt_signature(opt_cmd_a)
        has_checkpoint_trading_a = os.path.exists(trading_mode_a_saved) and not args.fresh
        # --skip_optuna：強制沿用既有風控參數，跳過 Optuna 風控優化
        if args.skip_optuna:
            if os.path.exists(trading_mode_a_saved):
                has_checkpoint_trading_a = True
            else:
                raise RuntimeError(
                    "--skip_optuna 需要沿用既有模式 A 風控參數，但找不到 best_trading_params_mode_a.json！"
                    "請先正常執行一次（不加 --skip_optuna）以建立基準風控參數。")
        # Checkpoint 內容驗證：優化器原始碼或旗標一旦變動（或為舊版無指紋的 checkpoint），
        # 既有風控參數即視為過時，拒絕沿用並重新優化，避免靜默套用舊參數。
        # 註：--skip_optuna 為使用者明示沿用既有參數（且不讀 progress json、無指紋可比），故豁免此驗證。
        if has_checkpoint_trading_a and not args.skip_optuna \
                and results["mode_a"].get("opt_signature") != expected_sig_a:
            print("\n⚠️ [Checkpoint 失效] 模式 A 風控優化器原始碼或旗標已變更（或為舊版無指紋 checkpoint），"
                  "將忽略既有 best_trading_params_mode_a.json 並重新優化。")
            has_checkpoint_trading_a = False

        mode_a_params = {}
        if has_checkpoint_trading_a:
            print(f"\n[續傳/復原] 偵測到已存在的模式 A 風控參數 {trading_mode_a_saved}，直接載入並跳過優化...")
            shutil.copy2(trading_mode_a_saved, BEST_TRADING_PARAMS_PATH)
            mode_a_params = load_trading_params(trading_mode_a_saved)
        else:
            # 移除舊的交易參數以防干擾風控優化
            if os.path.exists(BEST_TRADING_PARAMS_PATH):
                os.remove(BEST_TRADING_PARAMS_PATH)

            # 更新 config 中的早停設定為風控專用
            update_config_var("EARLY_STOPPING_ROUNDS", trad_es_str)

            run_cmd(opt_cmd_a, f"模式 A：交易與風控參數最佳化 (Walk-Forward + 市況過濾器, {_cfg.TRADING_OPT_START_DATE} ~ {mode_a_cutoff_str})")

            if os.path.exists(BEST_TRADING_PARAMS_PATH):
                mode_a_params = load_trading_params(BEST_TRADING_PARAMS_PATH)
                shutil.copy2(BEST_TRADING_PARAMS_PATH, trading_mode_a_saved)
                print(f"  已將模式 A 風控參數另存至 best_trading_params_mode_a.json")

        results["mode_a"]["params"] = mode_a_params
        results["mode_a"]["opt_signature"] = expected_sig_a
        save_progress(results)
        
        # A9. 在樣本外超級牛市進行模擬交易 (mode_a_oos_start ~ latest_date，動態推算)
        has_checkpoint_sim_a = ("oos_return" in results["mode_a"]) and ("oos_mdd" in results["mode_a"]) and not args.fresh and not args.skip_optuna
        # 修正：若模擬結果為 None (先前解析錯誤導致)，則強制重新執行以獲取正確數據
        if has_checkpoint_sim_a and (results["mode_a"].get("oos_return") is None or results["mode_a"].get("oos_mdd") is None):
            print("  [提示] 偵測到模擬交易結果為 None (可能為先前解析錯誤的無效數據)，將重新執行模擬...")
            has_checkpoint_sim_a = False
            
        if has_checkpoint_sim_a:
            print(f"\n[續傳/復原] 偵測到已存在的模式 A 模擬交易結果，跳過模擬交易回測...")
        else:
            # 確保 BACKTEST_DATE 設為模式 A 截斷日，以加載模型 A
            update_config_var("BACKTEST_DATE", f'"{MODE_A_CUTOFF_DATE}"')

            sim_stdout, _ = run_cmd([
                sys.executable, "trading_sim.py",
                "-s", mode_a_oos_start,
                "-e", latest_date,
                "-c", str(args.capital)
            ], f"模式 A：樣本外 (OOS) 超級牛市模擬交易回測 (Model A, {mode_a_oos_start} ~ {latest_date})")
            
            ret_a, mdd_a = parse_sim_output(sim_stdout)
            if ret_a is None or mdd_a is None:
                print("⚠️ [警告] 無法解析模式 A 模擬交易結果！請檢查 trading_sim.py 輸出是否正常。")
            results["mode_a"]["oos_return"] = ret_a
            results["mode_a"]["oos_mdd"] = mdd_a
            save_progress(results)
            
        # B1. 更新 config 變數
        update_config_var("BACKTEST_DATE", "None")
        update_config_var("RUN_OPTIMIZATION", "False") # 沿用模式 A 的最佳因子
        
        # B6. 執行全週期風控參數優化
        trading_mode_b_saved = os.path.join(BASE_DIR, "configs", "best_trading_params_mode_b.json")
        opt_cmd_b = [
            sys.executable, "scripts/optimize_trading_params.py",
            "-t", str(args.trading_trials),
            "-s", _cfg.TRADING_OPT_START_DATE,
            "-e", latest_date,
            "-c", str(args.capital),
            "-j", str(optuna_jobs),
            "-wf",
            "--regime",
            # 模式 B 為實盤部署組，採近期加權中位數讓最新窗口（唯一涵蓋當下牛市）主導，
            # 權重 = 2^i（最新窗是最舊窗的 8 倍），避免被舊窗中位數稀釋。mode_a/oos 維持普通中位數。
            "--recency_weight", "2",
            "--deploy"
        ]
        expected_sig_b = compute_opt_signature(opt_cmd_b)
        has_checkpoint_trading_b = os.path.exists(trading_mode_b_saved) and not args.fresh
        # --skip_optuna：強制沿用既有風控參數，跳過 Optuna 風控優化
        if args.skip_optuna:
            if os.path.exists(trading_mode_b_saved):
                has_checkpoint_trading_b = True
            else:
                raise RuntimeError(
                    "--skip_optuna 需要沿用既有模式 B 風控參數，但找不到 best_trading_params_mode_b.json！"
                    "請先正常執行一次（不加 --skip_optuna）以建立基準風控參數。")

        # Checkpoint: 檢查是否能復原 Mode B 的模型以節省時間
        # 注意：模型還原僅依檔案存在判定，與風控優化器指紋解耦——優化器旗標/目標函式變動
        # 只需重跑風控優化，不應連帶強制重建特徵與重訓模型 (B2/B3)。
        has_mode_b_model = False
        # --skip_optuna 時，模型必須重算（特徵/訓練），不從 checkpoint 還原
        if has_checkpoint_trading_b and not args.skip_optuna:
            has_mode_b_model = restore_models(".mode_b")

        if has_mode_b_model:
            print("  [續傳/復原] 成功從備份還原模式 B 模型，跳過特徵重建與重訓 (B2/B3)。")
        else:
            # B2. 重建特徵工程
            run_cmd([sys.executable, "auto_pipeline.py", "-s", "f"], "模式 B：重建特徵工程 (全數據覆蓋)")

            # B3. 重訓模型 B (包含牛市數據)
            run_cmd([sys.executable, "auto_pipeline.py", "-s", "t"], "模式 B：重訓 LightGBM 模型 (包含超級牛市)")

            backup_models(".mode_b")

        # 風控參數 checkpoint 內容驗證：優化器原始碼或旗標一旦變動（或為舊版無指紋 checkpoint），
        # 既有風控參數即視為過時，拒絕沿用並重新優化。與上方模型還原刻意解耦。
        param_checkpoint_valid_b = has_checkpoint_trading_b
        if param_checkpoint_valid_b and not args.skip_optuna \
                and results["mode_b"].get("opt_signature") != expected_sig_b:
            print("\n⚠️ [Checkpoint 失效] 模式 B 風控優化器原始碼或旗標已變更（或為舊版無指紋 checkpoint），"
                  "將忽略既有 best_trading_params_mode_b.json 並重新優化。")
            param_checkpoint_valid_b = False

        mode_b_params = {}
        if param_checkpoint_valid_b:
            print(f"\n[續傳/復原] 偵測到已存在的模式 B 風控參數 {trading_mode_b_saved}，直接載入並跳過優化...")
            shutil.copy2(trading_mode_b_saved, BEST_TRADING_PARAMS_PATH)
            mode_b_params = load_trading_params(trading_mode_b_saved)
        else:
            # B4. 移除模式 A 的最佳交易參數以防干擾模式 B 優化
            if os.path.exists(BEST_TRADING_PARAMS_PATH):
                os.remove(BEST_TRADING_PARAMS_PATH)

            # B5. 更新 config 中的早停設定為風控專用
            update_config_var("EARLY_STOPPING_ROUNDS", trad_es_str)

            # B6. 執行全週期風控參數優化 (覆蓋整個牛市)
            run_cmd(opt_cmd_b, f"模式 B：交易與風控參數全週期最佳化 (Walk-Forward + 市況過濾器, {_cfg.TRADING_OPT_START_DATE} ~ {latest_date})")

            if os.path.exists(BEST_TRADING_PARAMS_PATH):
                mode_b_params = load_trading_params(BEST_TRADING_PARAMS_PATH)
                shutil.copy2(BEST_TRADING_PARAMS_PATH, trading_mode_b_saved)
                print(f"  已將模式 B 風控參數另存至 best_trading_params_mode_b.json")

        results["mode_b"]["params"] = mode_b_params
        results["mode_b"]["opt_signature"] = expected_sig_b
        if not param_checkpoint_valid_b:
            # 參數已重新優化，舊的回測結果必須作廢，否則報告數字仍是舊參數的
            results["mode_b"].pop("full_return", None)
            results["mode_b"].pop("full_mdd", None)
            # 候選參數變了，「候選 vs 現行」潔淨 OOS 比較也必須重跑，否則會拿舊候選的比較結果冒充新的
            results["mode_b"].pop("cmp_candidate_oos_return", None)
            results["mode_b"].pop("cmp_candidate_oos_mdd", None)
            results["mode_b"].pop("cmp_incumbent_oos_return", None)
            results["mode_b"].pop("cmp_incumbent_oos_mdd", None)
        save_progress(results)
        
        # B7. 執行全週期模擬交易回測（優化窗 = 回測窗，起點同 TRADING_OPT_START_DATE）
        has_checkpoint_sim_b = ("full_return" in results["mode_b"]) and ("full_mdd" in results["mode_b"]) and not args.fresh and not args.skip_optuna
        # 修正：若模擬結果為 None (先前解析錯誤導致)，則強制重新執行以獲取正確數據
        if has_checkpoint_sim_b and (results["mode_b"].get("full_return") is None or results["mode_b"].get("full_mdd") is None):
            print("  [提示] 偵測到模擬交易結果為 None (可能為先前解析錯誤的無效數據)，將重新執行模擬...")
            has_checkpoint_sim_b = False
            
        if has_checkpoint_sim_b:
            print(f"\n[續傳/復原] 偵測到已存在的模式 B 模擬交易結果，跳過模擬交易回測...")
        else:
            # 確保 config 變數為 Mode B
            update_config_var("BACKTEST_DATE", "None")

            sim_stdout_b, _ = run_cmd([
                sys.executable, "trading_sim.py",
                "-s", _cfg.TRADING_OPT_START_DATE,
                "-e", latest_date,
                "-c", str(args.capital)
            ], f"模式 B：全週期 (含大牛市) 模擬交易回測 (Model B, {_cfg.TRADING_OPT_START_DATE} ~ {latest_date})")
            
            ret_b, mdd_b = parse_sim_output(sim_stdout_b)
            if ret_b is None or mdd_b is None:
                print("⚠️ [警告] 無法解析模式 B 模擬交易結果！請檢查 trading_sim.py 輸出是否正常。")
            results["mode_b"]["full_return"] = ret_b
            results["mode_b"]["full_mdd"] = mdd_b
            save_progress(results)

        # B7.5 候選 (mode_b) vs 現行 (incumbent) 潔淨 OOS 回測比較 ─────────────────
        # 部署決策必須排除 lookahead。trading_sim.py 以單一靜態模型「全區間預測」(無 walk-forward
        # 重訓，見 trading_sim.py:184)，而 Model B 的訓練集 (train.py 70/10/20 日期切割，BACKTEST_DATE
        # =None 不截斷) 涵蓋回測期前約 70%，故全週期回測前段屬樣本內、報酬受 lookahead 灌水，並會
        # 系統性偏袒「越激進越撈假錢」的寬鬆參數，使「候選 vs 現行」淪為誤導性訊號。因此本比較只在
        # Model B 的保留 OOS 視窗 (mode_a_oos_start ~ latest) 上跑，兩邊同用 Model B、同區間，唯一差異
        # 是風控參數：
        #   • 候選 = 本輪 optimize 產出的 best_trading_params_mode_b.json (此刻已在 best_trading_params.json)
        #   • 現行 = 本次執行前已部署的參數 (best_trading_params.json.workflow.bak)
        # 候選與現行的 best_params 完全相同時（--skip_optuna 沿用既有 mode_b，而部署檔往往就是 mode_b 的複本），
        # 兩次回測必然一模一樣，比較只會產出一個假的「平手」→ 直接跳過，報告寫明「本輪沒有候選可比」。
        def _best_params(path):
            try:
                with open(path, "r", encoding="utf-8") as _fh:
                    return json.load(_fh).get("best_params")
            except (OSError, ValueError):
                return None
        _cand_bp = _best_params(trading_mode_b_saved)
        cmp_identical = bool(backup_trading_exists and _cand_bp is not None
                             and _cand_bp == _best_params(BEST_TRADING_PARAMS_BAK))
        results["mode_b"]["cmp_identical"] = cmp_identical

        has_checkpoint_cmp = ("cmp_candidate_oos_return" in results["mode_b"]) \
                             and ("cmp_incumbent_oos_return" in results["mode_b"]) and not args.fresh and not args.skip_optuna
        # 現行結果為 None 有三種情況：首次執行無現行參數可比 (維持跳過)、候選與現行相同 (維持跳過)、
        # 先前解析失敗 (需重跑)。前兩者以 backup_trading_exists／cmp_identical 區分。
        if has_checkpoint_cmp and backup_trading_exists and not cmp_identical \
           and (results["mode_b"].get("cmp_candidate_oos_return") is None
                or results["mode_b"].get("cmp_incumbent_oos_return") is None):
            print("  [提示] 偵測到候選 vs 現行比較結果為 None (可能為先前解析錯誤的無效數據)，將重新執行模擬...")
            has_checkpoint_cmp = False

        if not backup_trading_exists:
            print("\n[候選 vs 現行] 找不到執行前的 best_trading_params.json（首次執行、無現行部署參數可比較），跳過此驗證。")
            results["mode_b"]["cmp_candidate_oos_return"] = None
            results["mode_b"]["cmp_candidate_oos_mdd"] = None
            results["mode_b"]["cmp_incumbent_oos_return"] = None
            results["mode_b"]["cmp_incumbent_oos_mdd"] = None
        elif cmp_identical:
            print("\n[候選 vs 現行] 候選 best_trading_params_mode_b.json 與執行前已部署的 best_trading_params.json "
                  "參數完全相同（--skip_optuna 沿用既有參數時的常態），本輪沒有候選可比，跳過此驗證。")
            results["mode_b"]["cmp_candidate_oos_return"] = None
            results["mode_b"]["cmp_candidate_oos_mdd"] = None
            results["mode_b"]["cmp_incumbent_oos_return"] = None
            results["mode_b"]["cmp_incumbent_oos_mdd"] = None
            save_progress(results)
        elif has_checkpoint_cmp:
            print(f"\n[續傳/復原] 偵測到已存在的候選 vs 現行潔淨 OOS 比較結果，跳過重跑...")
        else:
            update_config_var("BACKTEST_DATE", "None")

            # (1) 候選 (mode_b)：best_trading_params.json 此刻已是 mode_b，直接回測潔淨 OOS 視窗
            sim_cand, _ = run_cmd([
                sys.executable, "trading_sim.py",
                "-s", mode_a_oos_start,
                "-e", latest_date,
                "-c", str(args.capital)
            ], f"候選 vs 現行 (1/2)：候選 mode_b 參數 + Model B 潔淨 OOS 回測 ({mode_a_oos_start} ~ {latest_date})")
            ret_cand, mdd_cand = parse_sim_output(sim_cand)
            if ret_cand is None or mdd_cand is None:
                print("⚠️ [警告] 無法解析候選 (mode_b) OOS 回測結果！請檢查 trading_sim.py 輸出是否正常。")
            results["mode_b"]["cmp_candidate_oos_return"] = ret_cand
            results["mode_b"]["cmp_candidate_oos_mdd"] = mdd_cand

            # (2) 現行 (incumbent)：換上執行前已部署的參數，同模型同 OOS 視窗再跑一次
            shutil.copy2(BEST_TRADING_PARAMS_BAK, BEST_TRADING_PARAMS_PATH)
            sim_inc, _ = run_cmd([
                sys.executable, "trading_sim.py",
                "-s", mode_a_oos_start,
                "-e", latest_date,
                "-c", str(args.capital)
            ], f"候選 vs 現行 (2/2)：現行部署參數 + Model B 潔淨 OOS 回測 ({mode_a_oos_start} ~ {latest_date})")
            ret_inc, mdd_inc = parse_sim_output(sim_inc)
            if ret_inc is None or mdd_inc is None:
                print("⚠️ [警告] 無法解析現行參數 OOS 回測結果！請檢查 trading_sim.py 輸出是否正常。")
            results["mode_b"]["cmp_incumbent_oos_return"] = ret_inc
            results["mode_b"]["cmp_incumbent_oos_mdd"] = mdd_inc

            # 換回本次候選 (mode_b) 參數，供後續 B8 推理與正式報告使用
            shutil.copy2(trading_mode_b_saved, BEST_TRADING_PARAMS_PATH)
            save_progress(results)

        # B8. 執行推理預測，產生明天的買賣建議
        has_checkpoint_infer_b = results["mode_b"].get("inference_completed") and not args.fresh and not args.skip_optuna
        
        if has_checkpoint_infer_b:
            print(f"\n[續傳/復原] 偵測到已完成模式 B 推理預測，跳過推理...")
        else:
            # 確保 config 變數為 Mode B
            update_config_var("BACKTEST_DATE", "None")
            
            # 實驗推論與每日生產共用 predictions/prediction_<date>.txt：直接寫會覆蓋當日生產預測，並被
            # record_paper_trades.py（紙上交易掛單簿）與 StockSync.py（Drive）當成正式掛單——但 Model B 未把關、
            # 未上線。故推論前記下 predictions/ 原內容，推論後把變動的檔移到 reports/，再放回生產預測。
            pred_dir = os.path.join(BASE_DIR, "predictions")
            pred_before = {}
            if os.path.isdir(pred_dir):
                for _f in os.listdir(pred_dir):
                    if os.path.isfile(os.path.join(pred_dir, _f)):
                        with open(os.path.join(pred_dir, _f), "rb") as _fh:
                            pred_before[_f] = _fh.read()
            try:
                run_cmd([sys.executable, "auto_pipeline.py", "-s", "i"], "模式 B：模型推理預測（實驗輸出，不覆蓋生產預測）")
            finally:
                for _f in (os.listdir(pred_dir) if os.path.isdir(pred_dir) else []):
                    _path = os.path.join(pred_dir, _f)
                    if not os.path.isfile(_path):
                        continue
                    with open(_path, "rb") as _fh:
                        _content = _fh.read()
                    if pred_before.get(_f) == _content:
                        continue
                    _exp = os.path.join(BASE_DIR, "reports", f"workflow_mode_b_{_f}")
                    os.makedirs(os.path.dirname(_exp), exist_ok=True)
                    with open(_exp, "wb") as _fh:
                        _fh.write(_content)
                    if _f in pred_before:
                        with open(_path, "wb") as _fh:
                            _fh.write(pred_before[_f])
                    else:
                        os.remove(_path)
                    print(f"  [隔離] 實驗預測已移至 {os.path.relpath(_exp, BASE_DIR)}，predictions/{_f} 維持生產版本")
            results["mode_b"]["inference_completed"] = True
            save_progress(results)

        # ── C. 潔淨樣本外 (OOS) 風控參數泛化驗證 (修復問題 6) ─────────────────
        # mode B 的全週期報酬屬樣本內 (優化窗 = 回測窗)，無法回答「風控參數是否過擬合於
        # 優化窗內」。本階段以「凍結於 TRADING_OPT_START_DATE ~ MODE_A_CUTOFF、未見 OOS 牛市」
        # 的風控參數回測未見區間 (mode_a_oos_start ~ latest)，雙模型夾收真實前瞻泛化力：
        #   • Model A (凍結於 cutoff，無 lookahead 但會退化) → 下界
        #   • Model B (含最新訓練，無退化但對測試期有 lookahead) → 上界
        # 凍結參數直接沿用模式 A 的優化產物：兩者的優化設定（區間/旗標/輪數/模型）已完全
        # 相同，重跑只是重抽 Optuna 隨機性，故省去重複優化（約 1/4 實驗時間）。
        trading_oos_saved = os.path.join(BASE_DIR, "configs", "best_trading_params_mode_b_oos.json")

        if not mode_a_params or not os.path.exists(trading_mode_a_saved):
            raise RuntimeError("潔淨 OOS 驗證需沿用模式 A 風控參數，"
                               "但 best_trading_params_mode_a.json 不存在或為空，無法繼續。")

        # 凍結參數變動時（模式 A 重新優化），舊的下界/上界回測結果必須作廢
        if results["mode_b"].get("oos_val_params") != mode_a_params:
            for _k in ("oos_val_return_modelA", "oos_val_mdd_modelA",
                       "oos_val_return_modelB", "oos_val_mdd_modelB"):
                results["mode_b"].pop(_k, None)

        print(f"\n[潔淨 OOS] 凍結風控參數沿用模式 A 優化產物"
              f"（{_cfg.TRADING_OPT_START_DATE} ~ {mode_a_cutoff_str}），跳過重複優化。")
        shutil.copy2(trading_mode_a_saved, BEST_TRADING_PARAMS_PATH)
        shutil.copy2(trading_mode_a_saved, trading_oos_saved)
        oos_val_params = mode_a_params

        # 還原 Model A 作為「乾淨」預測大腦：下界回測用它（對測試期無 lookahead）
        restore_models(".mode_a")
        update_config_var("BACKTEST_DATE", f'"{MODE_A_CUTOFF_DATE}"')

        results["mode_b"]["oos_val_params"] = oos_val_params
        save_progress(results)

        # C2. 下界回測：凍結參數 + Model A，回測未見區間 (無 lookahead，但模型退化)
        #     此時 models/ 已是 Model A、BACKTEST_DATE 已對齊 cutoff (上方已設定)。
        has_ckpt_oos_a = (results["mode_b"].get("oos_val_return_modelA") is not None) \
                         and (results["mode_b"].get("oos_val_mdd_modelA") is not None) and not args.fresh and not args.skip_optuna
        if has_ckpt_oos_a:
            print(f"\n[續傳/復原] 偵測到已存在的 OOS 驗證 (Model A 下界) 回測結果，跳過...")
        else:
            sim_oos_a, _ = run_cmd([
                sys.executable, "trading_sim.py",
                "-s", mode_a_oos_start,
                "-e", latest_date,
                "-c", str(args.capital)
            ], f"潔淨 OOS：凍結風控參數 + Model A 回測 (下界, {mode_a_oos_start} ~ {latest_date})")
            ret_oos_a, mdd_oos_a = parse_sim_output(sim_oos_a)
            if ret_oos_a is None or mdd_oos_a is None:
                print("⚠️ [警告] 無法解析 OOS 驗證 (Model A 下界) 回測結果！")
            results["mode_b"]["oos_val_return_modelA"] = ret_oos_a
            results["mode_b"]["oos_val_mdd_modelA"] = mdd_oos_a
            save_progress(results)

        # C3. 上界回測：同一凍結參數 + Model B，回測同段未見區間 (無退化，但對測試期有 lookahead)
        has_ckpt_oos_b = (results["mode_b"].get("oos_val_return_modelB") is not None) \
                         and (results["mode_b"].get("oos_val_mdd_modelB") is not None) and not args.fresh and not args.skip_optuna
        if has_ckpt_oos_b:
            print(f"\n[續傳/復原] 偵測到已存在的 OOS 驗證 (Model B 上界) 回測結果，跳過...")
        else:
            restore_models(".mode_b")
            update_config_var("BACKTEST_DATE", "None")
            sim_oos_b, _ = run_cmd([
                sys.executable, "trading_sim.py",
                "-s", mode_a_oos_start,
                "-e", latest_date,
                "-c", str(args.capital)
            ], f"潔淨 OOS：凍結風控參數 + Model B 回測 (上界, {mode_a_oos_start} ~ {latest_date})")
            ret_oos_b, mdd_oos_b = parse_sim_output(sim_oos_b)
            if ret_oos_b is None or mdd_oos_b is None:
                print("⚠️ [警告] 無法解析 OOS 驗證 (Model B 上界) 回測結果！")
            results["mode_b"]["oos_val_return_modelB"] = ret_oos_b
            results["mode_b"]["oos_val_mdd_modelB"] = mdd_oos_b
            save_progress(results)

        # 實驗內部收尾於 Model B（與報告數字一致）；生產 models/ 由 finally 還原為執行前狀態，Model B 不自動上線
        restore_models(".mode_b")
        update_config_var("BACKTEST_DATE", "None")

        # ── 4. 產出最終實驗報告 ──────────────────────────────────────────────
        print("\n" + "=" * 80)
        print("   🎉 全自動化實驗流程順利完成！對比分析報告已輸出。 🎉")
        print("   報告位置: reports/workflow_experiment_report.md")
        print("=" * 80 + "\n")
        
    except Exception as ex:
        print(f"\n[嚴重異常] 實驗被異常中斷: {ex}")
        import traceback
        traceback.print_exc()
        
    finally:
        # ── 5. 還原環境設定 (確保不論成敗都還原設定檔) ──────────────────────
        print("\n[步驟 4/4] 正在還原原始設定檔與備份...")
        
        # 清理臨時的診斷報告，只保留 mode_a_regime_stability_report.txt 精裝版
        if os.path.exists(STABILITY_REPORT_PATH):
            try:
                os.remove(STABILITY_REPORT_PATH)
                print("  已清理臨時的 regime_stability_report.txt 診斷報告")
            except Exception:
                pass

        if os.path.exists(CONFIG_BAK):
            shutil.copy2(CONFIG_BAK, CONFIG_PATH)
            os.remove(CONFIG_BAK)
            print("  已還原 config.py 并清理臨時備份")
            
        if backup_factors_exists:
            if os.path.exists(BEST_FACTORS_BAK):
                shutil.copy2(BEST_FACTORS_BAK, BEST_FACTORS_PATH)
                os.remove(BEST_FACTORS_BAK)
                print("  已還原 best_factors.json 并清理臨時備份")
        else:
            if os.path.exists(BEST_FACTORS_PATH):
                os.remove(BEST_FACTORS_PATH)
                print("  已刪除實驗中新增的 best_factors.json 以還原原始狀態")
            if os.path.exists(BEST_FACTORS_BAK):
                os.remove(BEST_FACTORS_BAK)
            
        if backup_trading_exists:
            if os.path.exists(BEST_TRADING_PARAMS_BAK):
                shutil.copy2(BEST_TRADING_PARAMS_BAK, BEST_TRADING_PARAMS_PATH)
                os.remove(BEST_TRADING_PARAMS_BAK)
                print("  已還原 best_trading_params.json 并清理臨時備份")
        else:
            if os.path.exists(BEST_TRADING_PARAMS_PATH):
                os.remove(BEST_TRADING_PARAMS_PATH)
                print("  已刪除實驗中新增的 best_trading_params.json 以還原原始狀態")
            if os.path.exists(BEST_TRADING_PARAMS_BAK):
                os.remove(BEST_TRADING_PARAMS_BAK)

        # 生產模型與特徵檔還原為執行前狀態（見 snapshot_pre_run_state）。放在最後：大檔複製最可能失敗，
        # 放前面會連帶讓上方設定檔的還原被跳過。失敗時保留快照，下次執行開頭會自動還原。
        try:
            if restore_pre_run_state():
                shutil.rmtree(PRE_RUN_SNAPSHOT_DIR, ignore_errors=True)
                print(f"  已還原 models/ 與特徵檔為執行前狀態（模型指紋 {models_fingerprint()}）")
                print(f"  本次實驗的 Model B 未上線，保留於 models/*.mode_b（模型指紋 {models_fingerprint('.mode_b')}）")
                print("  ※ 要採用 Model B：把 config.py 的訓練設定改成與本次 Model B 相同（BACKTEST_DATE、DEFAULT_DECAY_LAMBDA 等），")
                print("    手動 python auto_pipeline.py -s train，並先走模型×參數把關（鐵律 #7／#8）；只複製 *.mode_b 會與特徵檔／設定不一致。")
        except Exception as _e:
            print(f"  [警告] 還原 models/ 與特徵檔失敗：{_e}")
            print(f"         快照保留於 {PRE_RUN_SNAPSHOT_DIR}，下次執行開頭會自動還原；也可手動複製回去。")


if __name__ == "__main__":
    main()
