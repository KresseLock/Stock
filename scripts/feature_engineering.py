# -*- coding: utf-8 -*-
"""
feature_engineering.py — 台灣股市特徵工程模組 (TWSE + FinMind 整合版)
====================================================
輸入: data/ 下的 TWSE 籌碼與 FinMind 財報 CSV
輸出: data/features/features_combined.parquet

特徵分組:
  A. 技術面 (OHLCV + TA)    — 均線、KD、RSI、MACD、布林帶、ATR、成交量比
  B. 法人籌碼                — 外資/投信/自營 買賣超、連續買超天數
  C. 信用交易 (融資券/借券)  — 融資餘額、融券餘額、借券餘額、資券比
  D. 持股分級 (TDCC)         — 大戶(百張+)比例、散戶比例、集中度
  E. 基本面與估值 (FinMind)  — 月營收、季報 (EPS/ROE/毛利率)、PER、PBR
  F. 市場情緒                — 當沖比、大盤法人淨買金額
  G. 標籤                    — 未來 N 天報酬率，用於 LightGBM 分類/回歸

注意: 以下模組級別的全域變數可由 run_feature_engineering.py 覆寫，
      以便從外部靈活調整所有因子參數，無需修改本檔案。
"""

import datetime
import glob
import os
import warnings
from functools import partial

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(BASE_DIR)

# 資料路徑唯一來源：config.py § 0
try:
    import sys as _sys
    if PARENT_DIR not in _sys.path:
        _sys.path.insert(0, PARENT_DIR)
    from config import (DATA_DIR, FEATURES_DIR as FEAT_DIR, FEATURES_PARQUET,
                        RAW_PRICE_DIR, RAW_CHIPS_DIR, RAW_MARGIN_DIR, RAW_TWSE_PER_DIR,
                        RAW_TAIFEX_DIR, RAW_SHAREHOLDING_DIR, RAW_FINANCIAL_DIR)
except ImportError:
    # ↓ fallback 必須與 config.py § 0 一致
    DATA_DIR = os.path.normpath(os.path.join(PARENT_DIR, "data"))
    FEAT_DIR = os.path.join(DATA_DIR, "features")
    FEATURES_PARQUET = os.path.join(FEAT_DIR, "features_combined.parquet")
    RAW_PRICE_DIR        = os.path.join(DATA_DIR, "raw_price")
    RAW_CHIPS_DIR        = os.path.join(DATA_DIR, "raw_chips")
    RAW_MARGIN_DIR       = os.path.join(DATA_DIR, "raw_margin")
    RAW_TWSE_PER_DIR     = os.path.join(DATA_DIR, "raw_twse_per")
    RAW_TAIFEX_DIR       = os.path.join(DATA_DIR, "raw_taifex")
    RAW_SHAREHOLDING_DIR = os.path.join(DATA_DIR, "raw_shareholding")
    RAW_FINANCIAL_DIR    = os.path.join(DATA_DIR, "raw_financial")
os.makedirs(FEAT_DIR, exist_ok=True)

# ── 載入中央控制面板標籤設計參數 ──────────────────────────
try:
    import sys as _sys
    _parent = os.path.dirname(BASE_DIR)
    if _parent not in _sys.path:
        _sys.path.insert(0, _parent)
    from config import (
        LABEL_STRONG_QUANTILE, LABEL_WEAK_QUANTILE,
        LABEL_STRONG_MIN_RET, LABEL_WEAK_MAX_RET,
        MOMENTUM_WINDOWS, APPLY_BEST_FACTORS_TA,
        LABEL_BASIS, ADJUST_EX_RIGHTS, FIX_GROWTH_FEATURES,
    )
except ImportError:
    LABEL_STRONG_QUANTILE = 0.80   # 強勢股 (label=2) 横截面百分位排名門櫛 (前 20%)
    LABEL_WEAK_QUANTILE   = 0.20   # 弱勢股 (label=0) 横截面百分位排名門櫛 (後 20%)
    LABEL_STRONG_MIN_RET  = 0.00   # 強勢股絕對報酬率必須 > 此值 (空頭崩盤防線)
    LABEL_WEAK_MAX_RET    = -0.02  # 絕對跌幅超過此值強制歸類弱勢 (大跌個股防線)
    MOMENTUM_WINDOWS      = [3, 10, 20]
    APPLY_BEST_FACTORS_TA = True
    LABEL_BASIS           = "close"
    ADJUST_EX_RIGHTS      = False
    FIX_GROWTH_FEATURES   = False

# ══════════════════════════════════════════════════════
# 可由外部覆寫的全域參數 (預設值)
# 實際生效的值由 run_feature_engineering.py 的設定區決定
# ══════════════════════════════════════════════════════

# 技術指標參數
MA_WINDOWS           = [9, 20, 32, 52]
RSI_PERIOD           = 7
ATR_PERIOD           = 18
KD_PERIOD            = 15
MACD_FAST            = 14
MACD_SLOW            = 38
MACD_SIGNAL          = 5
BOLL_WINDOW          = 35
BOLL_STD_MULT        = 2.49
VOL_MA_WINDOW        = 8

# 籌碼滾動加總週期
CHIPS_SUM_WINDOWS    = [6, 15, 21]

# 預測天數
FORECAST_DAYS   = [1, 2, 3]

# 因子模組開關
ENABLE_CHIPS        = True
ENABLE_MARGIN       = True
ENABLE_SHAREHOLDING = True
ENABLE_FINMIND      = True
ENABLE_SENTIMENT    = True

# 多核心運算設定 (-1 = 使用全部核心)
N_JOBS              = -1

# 滾動 Beta 計算窗口（交易日）
BETA_WINDOW         = 60


# ══════════════════════════════════════════════════════
# 因子參數的顯式傳遞
# ══════════════════════════════════════════════════════
# _compute_ta 在 joblib 子行程中執行，子行程會重新 import 本模組，
# 因此看不到 auto_pipeline._apply_best_params() 在父行程做的 setattr。
# 若讓 _compute_ta 直接讀模組全域，best_factors.json 的技術指標參數會被靜默忽略
# （2026-08-14 修復前的實況，詳見 tests/FACTOR_OBJECTIVE_PLAN.md §1）。
# 解法：在父行程用 current_factor_params() 快照，再顯式傳給每個 worker。

# 由 best_factors.json 控制、且會影響 TA 欄位名稱與數值的參數
_TA_OVERRIDABLE_KEYS = (
    "MA_WINDOWS", "RSI_PERIOD", "ATR_PERIOD", "KD_PERIOD",
    "MACD_FAST", "MACD_SLOW", "MACD_SIGNAL",
    "BOLL_WINDOW", "BOLL_STD_MULT", "VOL_MA_WINDOW",
)
# 由 config 提供、不受 best_factors 覆寫，但同樣需隨參數包傳入子行程
_TA_FIXED_KEYS = ("MOMENTUM_WINDOWS", "FORECAST_DAYS")

# 父行程以此暫存欄告知子行程要計算 T+1 開盤起算的報酬（子行程讀不到父行程的 setattr）
LABEL_BASIS_COL = "_label_next_open"

# 模組載入當下的預設值快照（早於任何 setattr），供 APPLY_BEST_FACTORS_TA=False 還原
_TA_DEFAULTS = {k: globals()[k] for k in _TA_OVERRIDABLE_KEYS}


def current_factor_params() -> dict:
    """快照目前生效的技術指標參數。

    必須在父行程呼叫，並把回傳值顯式傳給 _compute_ta；
    直接依賴模組全域會在多核心路徑下失效。
    APPLY_BEST_FACTORS_TA=False 時，可覆寫的部分退回模組預設值。
    """
    g = globals()
    src = _TA_DEFAULTS if not APPLY_BEST_FACTORS_TA else g
    p = {k: src[k] for k in _TA_OVERRIDABLE_KEYS}
    p.update({k: g[k] for k in _TA_FIXED_KEYS})
    return p



# ══════════════════════════════════════════════════════
# 工具函式
# ══════════════════════════════════════════════════════
def _to_float(series: pd.Series) -> pd.Series:
    # 移除千分位逗號，其餘交給 pd.to_numeric 處理 (遇到 "--" 或無法轉換的字串會安全地變成 NaN)
    s = series.astype(str).str.replace(",", "", regex=False)
    return pd.to_numeric(s, errors="coerce")

def _read_csv(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame()
    try:
        return pd.read_csv(path, encoding="utf-8-sig", dtype=str)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()

def load_target_stocks(file_path: str = "Stocks.txt") -> list:
    try:
        from scripts.utils import load_target_stocks as _load
        return _load(file_path)
    except ImportError:
        from utils import load_target_stocks as _load
        return _load(file_path)

def _is_weekend(date_obj: datetime.date) -> bool:
    """判斷是否為週六(5)或週日(6)，台股不開盤，直接跳過"""
    return date_obj.weekday() >= 5


def _add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """日曆效應特徵（僅依 date，0 前視）。台指期/選擇權結算日 = 每月第三個週三。"""
    d = pd.to_datetime(df["date"])
    df["cal_dow"] = d.dt.dayofweek.astype("float32")       # 0=週一 … 4=週五
    df["cal_month"] = d.dt.month.astype("float32")         # 1-12 季節性
    # 該月第一天 → 第一個週三 (週三=2) → +14 天 = 第三個週三 (結算日)
    firsts = d.dt.to_period("M").dt.to_timestamp()
    days_to_first_wed = (2 - firsts.dt.dayofweek) % 7
    third_wed = firsts + pd.to_timedelta(days_to_first_wed + 14, unit="D")
    df["cal_days_to_settle"] = ((third_wed - d).dt.days).clip(-15, 15).astype("float32")
    return df


def _compute_ex_factor(df: pd.DataFrame) -> pd.Series:
    """每列的除權息／減資調整係數＝參考價 ÷ 前一筆收盤；無事件為 1。df 須已依 stock_id, date 排序。

    來源：FinMind 股利檔（現金＋股票股利）。除權息日若該股無資料列，順延至下一筆。
    減資、分割不在股利檔內：TWSE 標記不比價（漲跌為 X）且跳動超過漲跌幅限制者，以當日開盤價近似參考價。
    """
    prev_close = df.groupby("stock_id")["close"].ffill().groupby(df["stock_id"]).shift()
    cash = pd.Series(0.0, index=df.index)
    stock = pd.Series(0.0, index=df.index)

    for sid, g in df.groupby("stock_id"):
        div = _read_csv(os.path.join(RAW_FINANCIAL_DIR, f"{sid}_dividend.csv"))
        if div.empty:
            continue
        dates = g["date"].to_numpy()
        for date_col, value_cols, target in (
            ("CashExDividendTradingDate", ("CashEarningsDistribution", "CashStatutorySurplus"), cash),
            ("StockExDividendTradingDate", ("StockEarningsDistribution", "StockStatutorySurplus"), stock),
        ):
            if date_col not in div.columns:
                continue
            ev = pd.DataFrame({"d": pd.to_datetime(div[date_col], errors="coerce"),
                               "v": sum(_to_float(div[c]).fillna(0) for c in value_cols if c in div.columns)})
            ev = ev[ev["d"].notna() & (ev["v"] > 0)].drop_duplicates()
            for d, v in ev.itertuples(index=False):
                i = dates.searchsorted(d.to_datetime64())
                if 0 < i < len(dates):   # 資料起點以前或尚未發生的事件略過
                    target.loc[g.index[i]] += v

    fac = (prev_close - cash) / (1 + stock / 10) / prev_close
    if "漲跌(+/-)" in df.columns:
        no_compare = df["漲跌(+/-)"].astype(str).str.strip().str.upper().eq("X")
        jump = no_compare & ((df["close"] / (prev_close * fac) - 1).abs() > 0.105)
        fac = fac.where(~jump, df["open"] / prev_close)
    return fac.where(fac > 0, 1.0).fillna(1.0)


# ══════════════════════════════════════════════════════
# A. 技術面特徵
# ══════════════════════════════════════════════════════
def _compute_ta(g: pd.DataFrame, p: dict = None) -> pd.DataFrame:
    """計算技術面特徵。

    p: 由 current_factor_params() 產生的參數包。在多核心路徑下**必須顯式傳入**，
       省略時退回讀模組全域（僅適用於同行程呼叫）。
    """
    if p is None:
        p = current_factor_params()
    ma_windows  = p["MA_WINDOWS"]
    rsi_period  = p["RSI_PERIOD"]
    atr_period  = p["ATR_PERIOD"]
    kd_period   = p["KD_PERIOD"]
    macd_fast   = p["MACD_FAST"]
    macd_slow   = p["MACD_SLOW"]
    macd_signal = p["MACD_SIGNAL"]
    boll_window = p["BOLL_WINDOW"]
    boll_std    = p["BOLL_STD_MULT"]
    vol_ma      = p["VOL_MA_WINDOW"]
    momentum_windows = p["MOMENTUM_WINDOWS"]
    forecast_days    = p["FORECAST_DAYS"]

    c, h, l, v, o = g["close"], g["high"], g["low"], g["volume"], g["open"]
    # 還原除權息（_cum_factor 由父行程在 ADJUST_EX_RIGHTS=True 時加入）：以累積係數往後還原，
    # 不使用未來事件；帶價格單位的指標最後再乘回當日尺度，與原始收盤價可比。
    cum = g["_cum_factor"] if "_cum_factor" in g.columns else None
    if cum is not None:
        c, h, l, o = c / cum, h / cum, l / cum, o / cum

    # 均線與乖離率 (由外部參數 MA_WINDOWS 控制)
    for w in ma_windows:
        g[f"ma{w}"] = c.rolling(w, min_periods=1).mean()
        g[f"bias{w}"] = (c - g[f"ma{w}"]) / (g[f"ma{w}"] + 1e-9)  # 乖離率 (Bias Ratio)
    if len(ma_windows) >= 2:
        short, long_ = ma_windows[0], ma_windows[-1]
        g["ma_short_over_long"] = g[f"ma{short}"] / (g[f"ma{long_}"] + 1e-9)

    # 布林通道
    std_boll = c.rolling(boll_window, min_periods=5).std()
    g["boll_mid"] = c.rolling(boll_window, min_periods=1).mean()
    g["boll_up"]  = g["boll_mid"] + boll_std * std_boll
    g["boll_dn"]  = g["boll_mid"] - boll_std * std_boll
    g["boll_pct"] = (c - g["boll_dn"]) / (g["boll_up"] - g["boll_dn"] + 1e-9)

    # RSI
    delta = c.diff()
    gain  = delta.clip(lower=0).rolling(rsi_period, min_periods=1).mean()
    loss  = (-delta.clip(upper=0)).rolling(rsi_period, min_periods=1).mean()
    g[f"rsi{rsi_period}"] = 100 - 100 / (1 + gain / (loss + 1e-9))

    # MACD
    ema_fast = c.ewm(span=macd_fast, adjust=False).mean()
    ema_slow = c.ewm(span=macd_slow, adjust=False).mean()
    g["macd"]      = ema_fast - ema_slow
    g["macd_sig"]  = g["macd"].ewm(span=macd_signal, adjust=False).mean()
    g["macd_hist"] = g["macd"] - g["macd_sig"]

    # KD 隨機指標
    low_n  = l.rolling(kd_period, min_periods=1).min()
    high_n = h.rolling(kd_period, min_periods=1).max()
    rsv = (c - low_n) / (high_n - low_n + 1e-9) * 100
    g[f"k{kd_period}"] = rsv.ewm(com=2, adjust=False).mean()
    g[f"d{kd_period}"] = g[f"k{kd_period}"].ewm(com=2, adjust=False).mean()

    # ATR (真實波幅)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    g[f"atr{atr_period}"]     = tr.rolling(atr_period, min_periods=1).mean()
    g[f"atr{atr_period}_pct"] = g[f"atr{atr_period}"] / (c + 1e-9)
    # 期間無關的正規別名：風控引擎（trading_sim / inference）一律讀這欄，
    # 避免 ATR_PERIOD 一變動就找不到 atr18_pct 而讓 ATR 停損靜默失效。
    g["atr_pct"] = g[f"atr{atr_period}_pct"]

    # 成交量
    g[f"vol_ma{vol_ma}"]    = v.rolling(vol_ma, min_periods=1).mean()
    g[f"vol_ratio{vol_ma}"] = v / (g[f"vol_ma{vol_ma}"] + 1)

    # 報酬率
    g["ret1"]      = c.pct_change(1)
    g["ret5"]      = c.pct_change(5)
    g["amplitude"] = (h - l) / (o + 1e-9)

    # 多週期動能特徵
    for w in momentum_windows:
        g[f"ret{w}"] = c.pct_change(w)
    g["up_days_5"] = (c.diff() > 0).astype(int).rolling(5, min_periods=1).sum()

    # 52 週高點距離（近高點 = 強動能訊號；-0.05 表示距高點 5%）
    _high_52w = c.rolling(252, min_periods=60).max()
    g["pct_from_52w_high"] = c / (_high_52w + 1e-9) - 1

    # 均值回歸 Z-Score（收盤價偏離 N 日均值、以波動標準化；越負越超賣）
    # 移植自 fortune-main §1.5 異常檢測「抄底」思想。台股回測顯示二元抄底規則不成立，
    # 但 -z 連續值對次日報酬有穩健正 RankIC，故作為「連續特徵」而非二元進場訊號。
    for w in (20, 60):
        _zmean = c.rolling(w, min_periods=w).mean()
        _zstd  = c.rolling(w, min_periods=w).std()
        g[f"close_z{w}"] = (c - _zmean) / (_zstd + 1e-9)

    # 標籤 (預測未來 N 天收益率)
    for d in forecast_days:
        g[f"next_ret_{d}"] = c.shift(-d) / c - 1
        if LABEL_BASIS_COL in g.columns:   # T+1 開盤 → 第 d 日收盤（僅供產生標籤，存檔前移除）
            g[f"_exec_ret_{d}"] = c.shift(-d) / o.shift(-1) - 1

    if cum is not None:
        price_level_cols = ([f"ma{w}" for w in ma_windows]
                            + ["boll_mid", "boll_up", "boll_dn", "macd", "macd_sig", "macd_hist", f"atr{atr_period}"])
        for col in price_level_cols:
            g[col] = g[col] * cum
        g["_adj_close"] = c

    return g


# ══════════════════════════════════════════════════════
# B. 法人籌碼特徵
# ══════════════════════════════════════════════════════
def _load_chips_one_day(date_str: str, target_stocks: list) -> pd.DataFrame:
    path = os.path.join(RAW_CHIPS_DIR,f"{date_str}_chips.csv")
    df = _read_csv(path)
    if df.empty: return pd.DataFrame()
    df["證券代號"] = df["證券代號"].astype(str).str.strip()
    df = df[df["證券代號"].isin(target_stocks)].copy()
    if df.empty: return pd.DataFrame()
    col_map = {"證券代號": "stock_id", "外陸資買賣超股數(不含外資自營商)": "fini_net",
               "投信買賣超股數": "sitc_net", "自營商買賣超股數": "dealer_net", "三大法人買賣超股數": "inst_net_total"}
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
    for col in ["fini_net", "sitc_net", "dealer_net", "inst_net_total"]:
        if col in df.columns: df[col] = _to_float(df[col])
    df["date"] = pd.to_datetime(date_str, format="%Y%m%d")
    return df[["stock_id", "date"] + [c for c in ["fini_net", "sitc_net", "dealer_net", "inst_net_total"] if c in df.columns]]

def _compute_chips_features(df_chips: pd.DataFrame) -> pd.DataFrame:
    df_chips = df_chips.sort_values(["stock_id", "date"]).reset_index(drop=True)
    for col in ["fini_net", "sitc_net", "dealer_net", "inst_net_total"]:
        if col not in df_chips.columns: continue
        sign_col = f"{col}_sign"
        df_chips[sign_col] = np.sign(df_chips[col])
        df_chips[f"{col}_streak"] = df_chips.groupby("stock_id")[sign_col].transform(
            lambda x: x.groupby((x != x.shift()).cumsum()).cumcount() + 1
        ) * df_chips[sign_col]
        df_chips.drop(columns=[sign_col], inplace=True)
        for w in CHIPS_SUM_WINDOWS:
            df_chips[f"{col}_sum{w}"] = df_chips.groupby("stock_id")[col].transform(
                lambda x: x.rolling(w, min_periods=1).sum()
            )
    return df_chips


# ══════════════════════════════════════════════════════
# C. 信用交易特徵
# ══════════════════════════════════════════════════════
def _load_margin_one_day(date_str: str, target_stocks: list) -> pd.DataFrame:
    df_m = _read_csv(os.path.join(RAW_MARGIN_DIR,f"{date_str}_margin.csv"))
    if not df_m.empty:
        df_m["代號"] = df_m["代號"].astype(str).str.strip()
        df_m = df_m[df_m["代號"].isin(target_stocks)].copy()
        if df_m.empty:
            df_m = pd.DataFrame()
        else:
            df_m = df_m.rename(columns={"代號": "stock_id", "今日餘額": "margin_bal", "今日餘額.1": "short_bal", "資券互抵": "offset"})
            for col in ["margin_bal", "short_bal", "offset"]:
                if col in df_m.columns: df_m[col] = _to_float(df_m[col])
            df_m = df_m[["stock_id"] + [c for c in ["margin_bal", "short_bal", "offset"] if c in df_m.columns]]
    df_s = _read_csv(os.path.join(RAW_MARGIN_DIR,f"{date_str}_sbl.csv"))
    if not df_s.empty:
        df_s["代號"] = df_s["代號"].astype(str).str.strip()
        df_s = df_s[df_s["代號"].isin(target_stocks)].copy()
        if df_s.empty:
            df_s = pd.DataFrame()
        else:
            df_s = df_s.rename(columns={"代號": "stock_id", "當日餘額": "sbl_bal", "當日賣出": "sbl_sell"})
            for col in ["sbl_bal", "sbl_sell"]:
                if col in df_s.columns: df_s[col] = _to_float(df_s[col])
            df_s = df_s[["stock_id"] + [c for c in ["sbl_bal", "sbl_sell"] if c in df_s.columns]]

    if df_m.empty and df_s.empty: return pd.DataFrame()
    elif df_m.empty: df = df_s
    elif df_s.empty: df = df_m
    else: df = pd.merge(df_m, df_s, on="stock_id", how="outer")
    df["date"] = pd.to_datetime(date_str, format="%Y%m%d")
    return df


# ══════════════════════════════════════════════════════
# D. 持股分級特徵
# ══════════════════════════════════════════════════════
def _load_shareholding_all() -> pd.DataFrame:
    paths = sorted(glob.glob(os.path.join(RAW_SHAREHOLDING_DIR,"*_shareholding.csv")))
    if not paths: return pd.DataFrame()
    dfs = []
    for p in paths:
        df = _read_csv(p)
        if df.empty: continue
        df["證券代號"] = df["證券代號"].astype(str).str.strip()
        df["持股分級"] = pd.to_numeric(df["持股分級"], errors="coerce")
        df["比例"]     = _to_float(df["占集保庫存數比例%"])
        df["資料日期"] = pd.to_datetime(df["資料日期"].astype(str), format="%Y%m%d", errors="coerce")
        dfs.append(df)
    if not dfs: return pd.DataFrame()
    raw = pd.concat(dfs, ignore_index=True)
    detail = raw[raw["持股分級"] < 17].copy()

    def _agg(grp):
        total_pct = grp["比例"].sum()
        return pd.Series({
            "big_holder_pct":   grp[grp["持股分級"] >= 11]["比例"].sum(),
            "small_holder_pct": grp[grp["持股分級"] <= 2]["比例"].sum(),
            "holder_hhi":       ((grp["比例"] / (total_pct + 1e-9)) ** 2).sum(),
        })
    res = (detail.groupby(["資料日期", "證券代號"])
                  .apply(_agg, include_groups=False)
                  .reset_index()
                  .rename(columns={"資料日期": "sh_date", "證券代號": "stock_id"}))
    
    # 集保資料通常為週五發布（最晚週六早），嚴格推移至下一個交易日 (BDay) 生效，避免週末前視偏差
    res["sh_date"] = res["sh_date"] + pd.tseries.offsets.BDay(1)
    return res
def _shift_finmind_date(d, rtype):
    """
    動態推移財報日期以消除前視偏差 (Look-ahead Bias)。
    """
    if rtype == "rev":
        # 很多公司10號晚上公告，嚴格延後到11號避免前視偏差
        return pd.Timestamp(year=d.year, month=d.month, day=11)
    elif rtype == "stmt":
        if d.month == 3: return pd.Timestamp(year=d.year, month=5, day=16)
        elif d.month == 6: return pd.Timestamp(year=d.year, month=8, day=15)
        elif d.month == 9: return pd.Timestamp(year=d.year, month=11, day=15)
        elif d.month == 12:
            return pd.Timestamp(year=d.year+1, month=4, day=1)
        else:
            return pd.NaT
    return d

# ══════════════════════════════════════════════════════
# E. 基本面與估值 (FinMind)
# ══════════════════════════════════════════════════════
def _eps_growth(df_stmt: pd.DataFrame):
    """逐季 EPS 成長率。分母取絕對值，去年同期為負時「虧轉盈」才會是正成長。"""
    eps = df_stmt[df_stmt["type"] == "EPS"].drop_duplicates("date")
    if eps.empty:
        return None
    q = pd.PeriodIndex(eps["date"], freq="Q")
    s = pd.Series(_to_float(eps["value"]).values, index=q)
    out = pd.DataFrame({"date": [_shift_finmind_date(d, "stmt") for d in eps["date"]]})
    for name, lag in (("EPS_qoq", 1), ("EPS_yoy", 4)):
        base = s[~s.index.duplicated(keep="last")].reindex(q - lag).values
        out[name] = (s.values - base) / np.where(base == 0, np.nan, np.abs(base))
    return out.dropna(subset=["date"]).drop_duplicates("date")


def _load_finmind_fundamentals(stock_id: str, all_dates: pd.DatetimeIndex) -> pd.DataFrame:
    merge_dfs = []

    # 1. 月營收
    rev_path = os.path.join(RAW_FINANCIAL_DIR,f"{stock_id}_monthly_revenue.csv")
    df_rev = _read_csv(rev_path)
    if not df_rev.empty:
        df_rev["date"]    = pd.to_datetime(df_rev["date"]).apply(lambda x: _shift_finmind_date(x, "rev"))
        df_rev["revenue"] = _to_float(df_rev["revenue"])
        rev_cols = ["date", "revenue"]
        if FIX_GROWTH_FEATURES:
            # 以營收年月對齊而非列位移，缺月時得到 NaN 而不是錯位比較
            month = _to_float(df_rev["revenue_year"]) * 12 + _to_float(df_rev["revenue_month"])
            by_month = pd.Series(df_rev["revenue"].values, index=month.values)
            by_month = by_month[~by_month.index.duplicated(keep="last")]
            for name, lag in (("Revenue_mom", 1), ("Revenue_yoy", 12)):
                base = by_month.reindex(month.values - lag).values
                df_rev[name] = np.where(base > 0, df_rev["revenue"].values / np.where(base > 0, base, 1) - 1, np.nan)
            rev_cols += ["Revenue_mom", "Revenue_yoy"]
        merge_dfs.append(df_rev[rev_cols].drop_duplicates("date"))

    # 2. 綜合損益表 (季報)
    stmt_path = os.path.join(RAW_FINANCIAL_DIR,f"{stock_id}_financial_stmt.csv")
    df_stmt = _read_csv(stmt_path)
    if not df_stmt.empty:
        df_stmt["date"]  = pd.to_datetime(df_stmt["date"])
        eps_growth = _eps_growth(df_stmt) if FIX_GROWTH_FEATURES else None
        if eps_growth is not None:
            merge_dfs.append(eps_growth)
        df_stmt["date"]  = df_stmt["date"].apply(lambda x: _shift_finmind_date(x, "stmt"))
        df_stmt = df_stmt.dropna(subset=["date"])
        df_stmt["value"] = _to_float(df_stmt["value"])
        piv = df_stmt.pivot_table(index="date", columns="type", values="value").reset_index()
        keep_cols = ["date"]
        for c in ["EPS", "GrossProfit", "OperatingIncome", "IncomeAfterTaxes", "Revenue"]:
            if c in piv.columns: keep_cols.append(c)
        merge_dfs.append(piv[keep_cols])

    # 3. 資產負債表 (季報)
    bal_path = os.path.join(RAW_FINANCIAL_DIR,f"{stock_id}_balance_sheet.csv")
    df_bal = _read_csv(bal_path)
    if not df_bal.empty:
        df_bal["date"]  = pd.to_datetime(df_bal["date"]).apply(lambda x: _shift_finmind_date(x, "stmt"))
        df_bal = df_bal.dropna(subset=["date"])
        df_bal["value"] = _to_float(df_bal["value"])
        piv = df_bal.pivot_table(index="date", columns="type", values="value").reset_index()
        keep_cols = ["date"]
        for c in ["TotalAssets", "Liabilities", "Equity"]:
            if c in piv.columns: keep_cols.append(c)
        merge_dfs.append(piv[keep_cols])

    # 4. 現金流量表 (季報)
    cf_path = os.path.join(RAW_FINANCIAL_DIR,f"{stock_id}_cashflow.csv")
    df_cf = _read_csv(cf_path)
    if not df_cf.empty:
        df_cf["date"]  = pd.to_datetime(df_cf["date"]).apply(lambda x: _shift_finmind_date(x, "stmt"))
        df_cf = df_cf.dropna(subset=["date"])
        df_cf["value"] = _to_float(df_cf["value"])
        piv = df_cf.pivot_table(index="date", columns="type", values="value").reset_index()
        keep_cols = ["date"]
        for c in ["CashFlowsFromOperatingActivities", "CashProvidedByInvestingActivities", "CashFlowsProvidedFromFinancingActivities"]:
            if c in piv.columns: keep_cols.append(c)
        merge_dfs.append(piv[keep_cols])

    # 5. 股利政策 (年/季)
    div_path = os.path.join(RAW_FINANCIAL_DIR,f"{stock_id}_dividend.csv")
    df_div = _read_csv(div_path)
    if not df_div.empty:
        # 注：股利(cash_dividend)通常來自宣告日或除權息日，FinMind 提供之 date 多為已知發布日
        # 若為決議年度，後續除息日也多半於當年 6~8 月前發生，因此不強制推移，直接使用其 date。
        df_div["date"]  = pd.to_datetime(df_div["date"])
        df_div["value"] = _to_float(df_div["CashEarningsDistribution"]) if "CashEarningsDistribution" in df_div.columns else np.nan
        df_div = df_div[["date", "value"]].dropna().drop_duplicates("date").rename(columns={"value": "cash_dividend"})
        merge_dfs.append(df_div)

    if not merge_dfs:
        return pd.DataFrame({"date": all_dates, "stock_id": stock_id})

    # 先組合所有可能的日期 (交易日 + 財報發布日)，再一次性 merge 與 ffill
    all_report_dates = pd.concat([mdf["date"] for mdf in merge_dfs]).drop_duplicates()
    full_dates = pd.DatetimeIndex(sorted(set(all_dates) | set(all_report_dates)))
    df_out = pd.DataFrame({"date": full_dates, "stock_id": stock_id})

    for mdf in merge_dfs:
        df_out = pd.merge(df_out, mdf, on="date", how="left")

    df_out = df_out.sort_values("date").ffill()
    df_out = df_out[df_out["date"].isin(all_dates)].copy()
    return df_out


# ══════════════════════════════════════════════════════
# F. 市場情緒特徵
# ══════════════════════════════════════════════════════
def _load_market_sentiment(date_str: str) -> dict:
    result = {}
    
    # 1. 讀取期交所外資台指期未平倉淨額
    taifex_path = os.path.join(RAW_TAIFEX_DIR,f"{date_str}_taifex_inst.csv")
    df_tf = _read_csv(taifex_path)
    if not df_tf.empty and "商品名稱" in df_tf.columns and "身份別" in df_tf.columns and "多空未平倉口數淨額" in df_tf.columns:
        # 尋找 商品名稱='TXF' 且 身份別包含'外資'
        txf = df_tf[df_tf["商品名稱"].astype(str).str.contains("TXF", na=False)]
        fini_txf = txf[txf["身份別"].astype(str).str.contains("外資", na=False)]
        if not fini_txf.empty:
            result["taifex_txf_fini_net_oi"] = _to_float(fini_txf["多空未平倉口數淨額"]).iloc[0]

    return result


# ══════════════════════════════════════════════════════
# 主建置函式
# ══════════════════════════════════════════════════════
def build_features(date_str: str, target_stocks: list) -> pd.DataFrame:
    df_p = _read_csv(os.path.join(RAW_PRICE_DIR,f"{date_str}_price.csv"))
    if df_p.empty: return None
    df_p["證券代號"] = df_p["證券代號"].astype(str).str.strip()
    df_p = df_p[df_p["證券代號"].isin(target_stocks)].copy()
    if df_p.empty: return None

    df_p = df_p.rename(columns={"證券代號": "stock_id", "開盤價": "open", "最高價": "high",
                                "最低價": "low", "收盤價": "close", "成交股數": "volume"})
    for col in ["open", "high", "low", "close", "volume"]:
        if col in df_p.columns: df_p[col] = _to_float(df_p[col])
    df_p["date"] = pd.to_datetime(date_str, format="%Y%m%d")

    merged = df_p

    # B. 法人籌碼 (以及外資持股、當沖)
    if ENABLE_CHIPS:
        df_c = _load_chips_one_day(date_str, target_stocks)
        if not df_c.empty:
            merged = pd.merge(merged, df_c.drop(columns=["date"], errors="ignore"), on="stock_id", how="left")
            
        # 讀取當沖
        df_dt = _read_csv(os.path.join(RAW_CHIPS_DIR,f"{date_str}_daytrading.csv"))
        if not df_dt.empty:
            df_dt["證券代號"] = df_dt["證券代號"].astype(str).str.strip()
            if "當日沖銷交易成交股數" not in df_dt.columns:
                df_dt = pd.DataFrame()
            else:
                df_dt = df_dt[df_dt["證券代號"].isin(target_stocks)][["證券代號", "當日沖銷交易成交股數"]]
                df_dt = df_dt.rename(columns={"證券代號": "stock_id", "當日沖銷交易成交股數": "daytrading_vol"})
                df_dt["daytrading_vol"] = _to_float(df_dt["daytrading_vol"])
                merged = pd.merge(merged, df_dt, on="stock_id", how="left")
                if "volume" in merged.columns:
                    merged["daytrading_pct"] = merged["daytrading_vol"] / (merged["volume"] + 1e-9)

        # 讀取外資持股
        df_fh = _read_csv(os.path.join(RAW_CHIPS_DIR,f"{date_str}_fini_holding.csv"))
        if not df_fh.empty:
            df_fh["證券代號"] = df_fh["證券代號"].astype(str).str.strip()
            
            # 支援舊版 CT152816 與新版 MI_QFIIS 的欄位名稱
            col_name = "外資及陸資投資持股率"
            if "全體外資及陸資持股比率" in df_fh.columns:
                col_name = "全體外資及陸資持股比率"
                
            if col_name in df_fh.columns:
                df_fh = df_fh[df_fh["證券代號"].isin(target_stocks)][["證券代號", col_name]]
                df_fh = df_fh.rename(columns={"證券代號": "stock_id", col_name: "fini_holding_pct"})
                df_fh["fini_holding_pct"] = _to_float(df_fh["fini_holding_pct"])
                merged = pd.merge(merged, df_fh, on="stock_id", how="left")
            else:
                print(f"  [警告] fini_holding_pct 欄位找不到，現有欄位: {df_fh.columns.tolist()}")

    # C. 信用交易
    if ENABLE_MARGIN:
        df_m = _load_margin_one_day(date_str, target_stocks)
        if not df_m.empty:
            merged = pd.merge(merged, df_m.drop(columns=["date"], errors="ignore"), on="stock_id", how="left")

    # TWSE 官方版 PER/PBR
    df_per = _read_csv(os.path.join(RAW_TWSE_PER_DIR,f"{date_str}_twse_per.csv"))
    if not df_per.empty:
        df_per["證券代號"] = df_per["證券代號"].astype(str).str.strip()
        required_cols = ["本益比", "股價淨值比", "殖利率(%)"]
        if not all(c in df_per.columns for c in required_cols):
            df_per = pd.DataFrame()
        else:
            df_per = df_per[df_per["證券代號"].isin(target_stocks)][["證券代號"] + required_cols]
            df_per = df_per.rename(columns={"證券代號": "stock_id", "本益比": "PER", "股價淨值比": "PBR", "殖利率(%)": "dividend_yield"})
            for c in ["PER", "PBR", "dividend_yield"]:
                df_per[c] = _to_float(df_per[c])
            merged = pd.merge(merged, df_per, on="stock_id", how="left")

    # F. 市場情緒 (大盤級)
    if ENABLE_SENTIMENT:
        sentiment = _load_market_sentiment(date_str)
        for k, v in sentiment.items():
            merged[k] = v

    return merged


def _transform_levels(g):
    # 信用交易變化
    for col in ["margin_bal", "short_bal", "sbl_bal"]:
        if col in g.columns:
            g[f"{col}_chg_5d"] = g[col].pct_change(5)
            g.drop(columns=[col], inplace=True)
            
    # 估值指標 Z-score (252天 = 一年)
    for col in ["PER", "PBR"]:
        if col in g.columns:
            g[f"{col}_zscore"] = (g[col] - g[col].rolling(252, min_periods=20).mean()) / (g[col].rolling(252, min_periods=20).std() + 1e-9)
            g.drop(columns=[col], inplace=True)
            
    # 財報成長率 (ffill 後，252天約為 YoY, 21天約為 MoM, 63天約為 QoQ)
    # FIX_GROWTH_FEATURES=True 時成長率已在 _load_finmind_fundamentals 依月／季算好
    if "Revenue" in g.columns and "Revenue_yoy" not in g.columns:
        g["Revenue_mom"] = g["Revenue"].pct_change(21)
        g["Revenue_yoy"] = g["Revenue"].pct_change(252)
    if "EPS" in g.columns and "EPS_yoy" not in g.columns:
        g["EPS_qoq"] = g["EPS"].pct_change(63)
        g["EPS_yoy"] = g["EPS"].pct_change(252)
    return g


def process_all_history_features(start_date_obj: datetime.date, end_date_obj: datetime.date, override_target_stocks: list = None):
    output_path = os.path.join(FEAT_DIR, "features_combined.parquet")
    
    if override_target_stocks is not None:
        target_stocks = override_target_stocks
    else:
        target_stocks = load_target_stocks()
        
    print(f"  目標股票: {len(target_stocks)} 檔")

    # Step 1: 逐日建立截面 (自動跳過週六週日與無開市的國定假日)
    dates_to_process = []
    delta = datetime.timedelta(days=1)
    curr = start_date_obj
    while curr <= end_date_obj:
        if not _is_weekend(curr):
            date_str = curr.strftime("%Y%m%d")
            # 判斷當天是否有收盤價日報 CSV，若無則代表是國定假日或無開市交易，直接跳過以提升效率
            price_path = os.path.join(RAW_PRICE_DIR,f"{date_str}_price.csv")
            if os.path.exists(price_path):
                dates_to_process.append(date_str)
        curr += delta

    print(f"  準備處理 {len(dates_to_process)} 個交易日資料，啟動多核心平行處理...")
    all_dfs = Parallel(n_jobs=N_JOBS)(
        delayed(build_features)(d, target_stocks) for d in dates_to_process
    )
    all_dfs = [df for df in all_dfs if df is not None and not df.empty]

    if not all_dfs:
        print("  [錯誤] 找不到任何原始資料，中止。")
        return

    df = pd.concat(all_dfs, ignore_index=True)
    df = df.sort_values(["stock_id", "date"]).reset_index(drop=True)

    def apply_parallel(df_grouped, func):
        res = Parallel(n_jobs=N_JOBS)(delayed(func)(group) for _, group in df_grouped)
        return pd.concat(res, ignore_index=True)

    # Step 2: 技術面 (A) + 法人籌碼衍生特徵 (B)
    # 因子參數必須在父行程快照後顯式傳入，子行程讀不到 setattr 的模組全域
    _p = current_factor_params()
    print("  計算技術面特徵 (含乖離率)... (多核心運算中)")
    print(f"  [生效因子] MA={_p['MA_WINDOWS']} RSI={_p['RSI_PERIOD']} ATR={_p['ATR_PERIOD']} "
          f"KD={_p['KD_PERIOD']} MACD={_p['MACD_FAST']}/{_p['MACD_SLOW']}/{_p['MACD_SIGNAL']} "
          f"Boll={_p['BOLL_WINDOW']}/{_p['BOLL_STD_MULT']} VolMA={_p['VOL_MA_WINDOW']} "
          f"Chips={CHIPS_SUM_WINDOWS}"
          + ("" if APPLY_BEST_FACTORS_TA else "  [APPLY_BEST_FACTORS_TA=False → TA 用預設值]"))
    df["ex_factor"] = _compute_ex_factor(df)
    if ADJUST_EX_RIGHTS:
        df["_cum_factor"] = df.groupby("stock_id")["ex_factor"].cumprod()
    if LABEL_BASIS == "next_open":
        df[LABEL_BASIS_COL] = True
    elif LABEL_BASIS != "close":
        raise ValueError(f"config.LABEL_BASIS 不支援: {LABEL_BASIS}")
    print(f"  [還原除權息] {'啟用' if ADJUST_EX_RIGHTS else '停用'}（事件 {int((df['ex_factor'] != 1).sum())} 筆） | "
          f"成長率修正={FIX_GROWTH_FEATURES} | 標籤起算={LABEL_BASIS}")
    df = apply_parallel(df.groupby("stock_id"), partial(_compute_ta, p=_p))
    df = df.sort_values(["stock_id", "date"]).reset_index(drop=True)
    ret_close = "_adj_close" if ADJUST_EX_RIGHTS else "close"   # 報酬類特徵的價格來源
    
    print("  計算相對大盤強弱指標 (Cross-Sectional RS) 與總體市場/板塊特徵 (方案 B)...")
    # 算出個股日漲跌幅
    df["close_pct"] = df.groupby("stock_id")[ret_close].pct_change()
    
    # 1. 計算總體市場特徵 (市場日均報酬、市場日上漲比例)
    market_stats = df.groupby("date").agg(
        market_mean_pct=("close_pct", "mean"),
        market_breadth_pct=("close_pct", lambda x: (x > 0).mean())
    ).reset_index()
    
    # 時間序列滾動平均 (避開未來資料)
    market_stats = market_stats.sort_values("date").reset_index(drop=True)
    market_stats["market_mean_ma5"] = market_stats["market_mean_pct"].rolling(5, min_periods=1).mean()
    market_stats["market_mean_ma20"] = market_stats["market_mean_pct"].rolling(20, min_periods=1).mean()
    market_stats["market_breadth_ma5"] = market_stats["market_breadth_pct"].rolling(5, min_periods=1).mean()
    market_stats["market_breadth_ma20"] = market_stats["market_breadth_pct"].rolling(20, min_periods=1).mean()
    
    # 合併市場特徵回主 df
    df = pd.merge(df, market_stats, on="date", how="left")
    
    # 計算相對大盤強弱 (RS)
    df["RS_1d"] = df["close_pct"] - df["market_mean_pct"]
    
    # 5日相對大盤強弱 (RS_5d)
    df["close_pct_5d"] = df.groupby("stock_id")[ret_close].pct_change(periods=5)
    df["RS_5d"] = df["close_pct_5d"] - df.groupby("date")["close_pct_5d"].transform("mean")

    # 多週期相對大盤強弱 (RS_{w}d)
    _mom_tmp_cols = []
    for w in MOMENTUM_WINDOWS:
        tmp_col = f"_close_pct_{w}d"
        df[tmp_col] = df.groupby("stock_id")[ret_close].pct_change(periods=w)
        df[f"RS_{w}d"] = df[tmp_col] - df.groupby("date")[tmp_col].transform("mean")
        _mom_tmp_cols.append(tmp_col)
    df = df.drop(columns=_mom_tmp_cols)

    # 滾動 Beta（個股相對大盤的市場敏感度，BETA_WINDOW 日窗口）
    # close_pct 與 market_mean_pct 均已在 df 中，可直接 groupby 計算
    # Beta > 1: 高於大盤波動（動能/成長股）；Beta < 1: 低於大盤波動（防禦股）
    print(f"  計算滾動 Beta 特徵 ({BETA_WINDOW} 日窗口)...")
    def _beta_group(grp):
        rolling_cov = grp["close_pct"].rolling(BETA_WINDOW, min_periods=BETA_WINDOW // 2).cov(grp["market_mean_pct"])
        rolling_var = grp["market_mean_pct"].rolling(BETA_WINDOW, min_periods=BETA_WINDOW // 2).var()
        grp["beta_60d"] = (rolling_cov / (rolling_var + 1e-12)).clip(-5, 5)
        return grp
    df = df.groupby("stock_id", group_keys=False).apply(_beta_group)

    # 2. 計算產業板塊情緒特徵 (Sector Strength)
    import json
    cat_path = os.path.join(BASE_DIR, "stock_categories.json")
    stock_to_industry = {}
    if os.path.exists(cat_path):
        try:
            with open(cat_path, "r", encoding="utf-8") as f:
                cats = json.load(f)
            for ind, stocks in cats.items():
                for sid in stocks.keys():
                    stock_to_industry[sid] = ind
            print(f"  成功讀取 stock_categories.json，已建立 {len(stock_to_industry)} 檔股票的產業分類映射。")
        except Exception as e:
            print(f"  [警告] 讀取 stock_categories.json 失敗: {e}")
            
    if stock_to_industry:
        df["stock_industry"] = df["stock_id"].map(stock_to_industry).fillna("未分類")
        
        # 每日各板塊的平均報酬
        sector_mean = df.groupby(["date", "stock_industry"])["close_pct"].mean().reset_index(name="sector_mean_pct")
        
        # 時間序列滾動平均 (5天)
        sector_mean = sector_mean.sort_values(["stock_industry", "date"]).reset_index(drop=True)
        sector_mean["sector_mean_ma5"] = sector_mean.groupby("stock_industry")["sector_mean_pct"].transform(lambda x: x.rolling(5, min_periods=1).mean())
        
        # 合併回主 df
        df = pd.merge(df, sector_mean, on=["date", "stock_industry"], how="left")
        df = df.drop(columns=["stock_industry"])
        
    df = df.drop(columns=["close_pct", "close_pct_5d"])

    if ENABLE_CHIPS and "fini_net" in df.columns:
        print("  計算籌碼連續買賣超特徵...")
        df = _compute_chips_features(df)

    # Step 3: 持股分級 (D, 週更, ffill)
    if ENABLE_SHAREHOLDING:
        sh = _load_shareholding_all()
        if not sh.empty:
            print("  合入持股分級資料...")
            sh = sh[sh["stock_id"].isin(target_stocks)].copy()
            # 使用 pd.merge + ffill 避免 MultiIndex 產生超大稀疏矩陣
            base_dates = df[["stock_id", "date"]].drop_duplicates()
            sh = sh.rename(columns={"sh_date": "date"})
            sh_daily = pd.merge(base_dates, sh, on=["stock_id", "date"], how="left")
            sh_daily = sh_daily.sort_values(["stock_id", "date"])
            cols_to_fill = ["big_holder_pct", "small_holder_pct", "holder_hhi"]
            sh_daily[cols_to_fill] = sh_daily.groupby("stock_id")[cols_to_fill].ffill()
            df = pd.merge(df, sh_daily[["stock_id", "date"] + [c for c in cols_to_fill if c in sh_daily.columns]], on=["stock_id", "date"], how="left")

    # Step 4: FinMind 基本面 (E, 月/季更 ffill)
    if ENABLE_FINMIND:
        print("  合入 FinMind 財報與估值特徵...")
        fm_dfs = []
        for stock_id in target_stocks:
            stock_dates = df[df["stock_id"] == stock_id]["date"]
            fm_dfs.append(_load_finmind_fundamentals(stock_id, stock_dates))
        if fm_dfs:
            fm_all = pd.concat(fm_dfs, ignore_index=True)
            df = pd.merge(df, fm_all, on=["stock_id", "date"], how="left")

    # Step 5: Convert Level Features to Ratio/Change (避免模型記住股票身份)
    print("  轉換絕對值特徵為相對比例 (消除 Level Bias)... (多核心運算中)")
    df = apply_parallel(df.groupby("stock_id"), _transform_levels)
    df = df.sort_values(["stock_id", "date"]).reset_index(drop=True)
    
    # 丟棄其餘的絕對數值財報欄位
    level_cols = ["Revenue", "EPS", "TotalAssets", "Liabilities", "Equity",
                  "GrossProfit", "OperatingIncome", "IncomeAfterTaxes",
                  "CashFlowsFromOperatingActivities", "CashProvidedByInvestingActivities",
                  "CashFlowsProvidedFromFinancingActivities", "cash_dividend"]
    df = df.drop(columns=[c for c in level_cols if c in df.columns], errors="ignore")

    # Step 6: 產生每日橫截面排序標籤 (Quantile Ranking Label) - 方案 C: 混合絕對與相對標籤
    print("  計算每日橫截面排序標籤 (Quantile Label)... (方案 C)")
    for d in FORECAST_DAYS:
        ret_col = f"_exec_ret_{d}" if LABEL_BASIS == "next_open" else f"next_ret_{d}"
        if ret_col in df.columns:
            # 每天在橫截面上針對未來的真實報酬做百分位排序
            rank = df.groupby("date")[ret_col].rank(pct=True)
            
            # 混合標籤設計 (方案 C)：
            # 強勢股 (2): 相對排名前 LABEL_STRONG_QUANTILE 且「絕對報酬必須 > LABEL_STRONG_MIN_RET」 (空頭崩盤時不勉強發出買入訊號)
            is_strong = (rank >= LABEL_STRONG_QUANTILE) & (df[ret_col] > LABEL_STRONG_MIN_RET)
            
            # 弱勢股 (0): 相對排名後 LABEL_WEAK_QUANTILE 或「絕對報酬 < LABEL_WEAK_MAX_RET」 (大跌個股防線)
            is_weak = (rank <= LABEL_WEAK_QUANTILE) | (df[ret_col] < LABEL_WEAK_MAX_RET)
            
            # 中性股 (1): 其他情況
            df[f"label_{d}"] = np.where(is_strong, 2, np.where(is_weak, 0, 1))
            
            # 處理原本 ret 為 NaN 的地方，讓 label 也保持 NaN
            df.loc[df[ret_col].isna(), f"label_{d}"] = np.nan

    # 暫存欄含未來報酬，存檔前必須移除，否則會被當成特徵
    df = df.drop(columns=[c for c in df.columns if c in ("_cum_factor", "_adj_close", LABEL_BASIS_COL) or c.startswith("_exec_ret_")])

    # 剔除標籤缺失的最後 N 天
    label_cols = [f"next_ret_{d}" for d in FORECAST_DAYS if f"next_ret_{d}" in df.columns]
    label_cols += [f"label_{d}" for d in FORECAST_DAYS if f"label_{d}" in df.columns]
    if label_cols:
        pass # 保留最新這幾天的資料，不能在這裡 dropna，否則 inference.py 會永遠落後 3 天

    # 清理 pct_change 除以 0 產生的 ±inf（融券/借券/融資餘額變化率、EPS 季/年增率等），
    # 統一轉為 NaN，避免下游 PSI/std 統計出現 "invalid value encountered" 警告。
    num_cols = df.select_dtypes(include=[np.number]).columns
    n_inf = int(np.isinf(df[num_cols].to_numpy()).sum())
    if n_inf > 0:
        df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)
        print(f"  已清理 {n_inf} 個 ±inf 值（pct_change 除零），轉為 NaN。")

    # 日曆效應特徵（移植自 fortune-main §1.3；僅依日期、0 前視、與量價正交）
    #   cal_dow            星期 (0=一 … 4=五)，台股回測顯示週二偏強、週一/週四偏弱
    #   cal_month          月份 (1-12)，捕捉季節性 (2/5/11 月偏強、3/9 月偏弱)
    #   cal_days_to_settle 距台指期/選擇權結算日 (每月第三個週三) 的日數，夾 [-15, 15]
    df = _add_calendar_features(df)

    # 排序與存檔
    id_cols = ["stock_id", "date"]
    df = df[id_cols + [c for c in df.columns if c not in id_cols]]
    df.to_parquet(output_path, engine="pyarrow", index=False)

    print(f"  特徵矩陣建置完成！共 {df.shape[0]} 筆樣本，{df.shape[1]-2} 個特徵欄位。")
    print(f"  存至: {output_path}")


if __name__ == "__main__":
    import argparse
    import json
    import sys
    
    # 確保 sys.path 包含上層根目錄
    PARENT_DIR = os.path.dirname(BASE_DIR)
    if PARENT_DIR not in sys.path:
        sys.path.insert(0, PARENT_DIR)
        
    try:
        from config import START_DATE, FEAT_N_JOBS
        # config.py 不定義 END_DATE，固定使用今日作為結束日期
        END_DATE = datetime.date.today()
    except ImportError:
        START_DATE = datetime.date(2020, 1, 1)
        END_DATE = datetime.date.today()
        FEAT_N_JOBS = -1

    parser = argparse.ArgumentParser(description="台股特徵工程核心模組")
    parser.add_argument("--backtest", type=str, help="指定日期執行單日預測與真實漲跌方向驗證 (時光機模式，格式: YYYYMMDD)")
    args = parser.parse_args()

    # 載入最佳參數 best_factors.json (若存在)
    best_factors_path = os.path.join(PARENT_DIR, "configs", "best_factors.json")
    if os.path.exists(best_factors_path):
        try:
            with open(best_factors_path, "r", encoding="utf-8") as f:
                factors = json.load(f)
            params = factors.get("best_params_for_run_feature_engineering", {})
            if params:
                print(f"[提示] 偵測到 best_factors.json，已載入最佳化因子參數進行特徵工程。")
                MA_WINDOWS        = params.get("MA_WINDOWS", MA_WINDOWS)
                RSI_PERIOD        = params.get("RSI_PERIOD", RSI_PERIOD)
                ATR_PERIOD        = params.get("ATR_PERIOD", ATR_PERIOD)
                KD_PERIOD         = params.get("KD_PERIOD", KD_PERIOD)
                MACD_FAST         = params.get("MACD_FAST", MACD_FAST)
                MACD_SLOW         = params.get("MACD_SLOW", MACD_SLOW)
                MACD_SIGNAL       = params.get("MACD_SIGNAL", MACD_SIGNAL)
                BOLL_WINDOW       = params.get("BOLL_WINDOW", BOLL_WINDOW)
                BOLL_STD_MULT     = params.get("BOLL_STD_MULT", BOLL_STD_MULT)
                VOL_MA_WINDOW     = params.get("VOL_MA_WINDOW", VOL_MA_WINDOW)
                CHIPS_SUM_WINDOWS = params.get("CHIPS_SUM_WINDOWS", CHIPS_SUM_WINDOWS)
                MOMENTUM_WINDOWS  = params.get("MOMENTUM_WINDOWS", MOMENTUM_WINDOWS)
        except Exception as e:
            print(f"[警告] 無法載入 best_factors.json ({e})，將使用預設因子參數。")

    target_stocks = load_target_stocks("Stocks.txt")
    print("=" * 60)
    print("  特徵工程提取工具啟動 (僅使用本地現有數據)")
    print("=" * 60)
    print(f"  目標股票檔數 : {len(target_stocks)} 檔")
    print(f"  均線週期設定 : {MA_WINDOWS}")
    print(f"  RSI 週期     : {RSI_PERIOD}")
    print(f"  並行核心數   : {FEAT_N_JOBS}")
    print("=" * 60)

    try:
        # 重算特徵工程
        N_JOBS = FEAT_N_JOBS
        process_all_history_features(START_DATE, END_DATE, override_target_stocks=target_stocks)
        print("-" * 60)
        print("  [完成] 特徵值提取與 Parquet 檔案建置完成！")
    except Exception as e:
        import traceback
        print(f"\n[錯誤] 特徵工程執行失敗: {e}")
        traceback.print_exc()

    # 時光機單日驗證回測模式
    if args.backtest:
        print("\n" + "=" * 60)
        print(f"  [時光機驗證模式] 基準日: {args.backtest}")
        print("=" * 60)
        try:
            import lightgbm as lgb
            bt_date = pd.to_datetime(args.backtest, format="%Y%m%d")
            parquet_path = FEATURES_PARQUET   # 唯一來源：config.py § 0
            if not os.path.exists(parquet_path):
                print("[錯誤] 找不到特徵 Parquet 檔案，無法執行回測")
            else:
                df_all = pd.read_parquet(parquet_path)
                df_all["date"] = pd.to_datetime(df_all["date"])
                
                # 篩選最近交易日
                avail_dates = sorted(df_all["date"].unique())
                if bt_date not in avail_dates:
                    closes = [d for d in avail_dates if d <= bt_date]
                    if not closes:
                        raise ValueError(f"指定日期 {args.backtest} 之前無資料")
                    bt_date = closes[-1]
                    print(f"  [提示] 自動對齊交易日: {bt_date.date()}")

                lbl_cols = [f"next_ret_{d}" for d in FORECAST_DAYS]
                ign_cols = ["stock_id", "date", "ex_factor"] + lbl_cols + [f"label_{d}" for d in FORECAST_DAYS]
                num_cols = df_all.select_dtypes(include=[np.number, bool]).columns
                feat_cols = [c for c in num_cols if c not in ign_cols]

                train_df = df_all[df_all["date"] < bt_date].dropna(subset=lbl_cols)
                test_df  = df_all[df_all["date"] == bt_date].copy()

                if train_df.empty or test_df.empty:
                    print("[錯誤] 訓練集或測試集為空，請確認日期範圍。")
                else:
                    X_tr = train_df[feat_cols]
                    X_te = test_df[feat_cols]
                    all_correct = []
                    
                    for day in FORECAST_DAYS:
                        label = f"next_ret_{day}"
                        y_tr = train_df[label]
                        # 簡單擬合回歸器
                        model = lgb.LGBMRegressor(n_estimators=100, learning_rate=0.03, max_depth=4, random_state=42+day, n_jobs=-1, verbose=-1)
                        model.fit(X_tr, y_tr)
                        preds = model.predict(X_te)

                        print(f"  ── 預測第 {day} 天 ({bt_date.date()} 後 {day} 個交易日) ──")
                        print(f"  {'股票':<6} | {'預測漲跌':<10} | {'實際漲跌':<10} | {'方向':<8}")
                        print(f"  {'-'*50}")
                        for idx, (_, row) in enumerate(test_df.iterrows()):
                            sid = row["stock_id"]
                            p_ret = preds[idx]
                            a_ret = row.get(label, np.nan)
                            p_str = f"+{p_ret*100:.2f}%" if p_ret > 0 else f"{p_ret*100:.2f}%"
                            a_str = f"+{a_ret*100:.2f}%" if a_ret > 0 else f"{a_ret*100:.2f}%"
                            if np.isnan(a_ret):
                                cor_str = "無真實資料"
                            else:
                                is_cor = np.sign(p_ret) == np.sign(a_ret)
                                cor_str = "[O] 正確" if is_cor else "[X] 錯誤"
                                all_correct.append(is_cor)
                            print(f"  {sid:<6} | {p_str:<10} | {a_str:<10} | {cor_str}")
                        print()
                        
                    valid = [x for x in all_correct if x is not None]
                    if valid:
                        win = sum(valid) / len(valid) * 100
                        print(f"  [回測總結] 基準日預測方向勝率: {win:.1f}%  ({sum(valid)}/{len(valid)} 正確)")
        except Exception as e:
            import traceback
            print(f"[錯誤] 時光機回測失敗: {e}")
            traceback.print_exc()
