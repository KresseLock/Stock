# -*- coding: utf-8 -*-
"""
inference.py — LightGBM 模型多天期推理 (極簡流線版)
====================================================
"""
import os
import sys

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

import json
import lightgbm as lgb
import pandas as pd
import numpy as np

# 統一設定路徑與環境
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

# 資料路徑唯一來源：config.py § 0
try:
    from config import FEATURES_PARQUET as DATA_PATH
except ImportError:
    # ↓ fallback 必須與 config.py § 0 一致（見該節說明）
    DATA_PATH = os.path.join(BASE_DIR, "data", "features", "features_combined.parquet")
MODEL_DIR = os.path.join(BASE_DIR, "models")

# ── 載入中央控制面板 config ──────────────────────────────────
try:
    from config import (
        BUY_THRESHOLD, SELL_THRESHOLD, STOP_LOSS_PCT, MAX_POSITIONS, FEE_RATE, TAX_RATE,
        ORDER_MARKUP_PCT, ORDER_MARKUP_HIGH_SCORE, ORDER_MARKUP_MID_SCORE,
        ORDER_MARKUP_HIGH_PCT, ORDER_MARKUP_MID_PCT, ORDER_MARKUP_LOW_PCT,
        REGIME_ADAPTIVE_ENABLED, REGIME_BUY_THRESHOLD, REGIME_MAX_POSITIONS,
        REGIME_BULL_TREND, REGIME_BEAR_TREND,
        REGIME_TREND_WINDOW, REGIME_TREND_MIN_PERIODS,
        ATR_STOP_ENABLED, ATR_STOP_MULTIPLIER, ATR_STOP_FLOOR_PCT, ATR_STOP_CEILING_PCT,
        REGIME_EXIT_PARAMS, TS_ACTIVATION_PCT, TS_PULLBACK_PCT, MIN_HOLD_DAYS,
        MKT_PANIC_MA5, MKT_PANIC_BREADTH, ENTRY_BULL_CONFIRM_DAYS,
        INFERENCE_NA_WARN_PCT, INFERENCE_NA_WATCH_COLS, EXIT_REGIME_LAG,
    )
except ImportError:
    BUY_THRESHOLD   = 10.0
    SELL_THRESHOLD  = 0.0
    STOP_LOSS_PCT   = -8.0
    FEE_RATE        = 0.001425
    TAX_RATE        = 0.003
    MAX_POSITIONS   = 5
    ORDER_MARKUP_PCT = None
    ORDER_MARKUP_HIGH_SCORE = 30.0; ORDER_MARKUP_MID_SCORE  = 20.0
    ORDER_MARKUP_HIGH_PCT   = 2.5;  ORDER_MARKUP_MID_PCT    = 2.0; ORDER_MARKUP_LOW_PCT = 1.5
    REGIME_ADAPTIVE_ENABLED = False; REGIME_BUY_THRESHOLD = {}; REGIME_MAX_POSITIONS = {}
    REGIME_BULL_TREND = 0.002; REGIME_BEAR_TREND = -0.002
    REGIME_TREND_WINDOW = 20; REGIME_TREND_MIN_PERIODS = 5
    ATR_STOP_ENABLED = False; ATR_STOP_MULTIPLIER = 1.5
    ATR_STOP_FLOOR_PCT = -15.0; ATR_STOP_CEILING_PCT = -5.0
    # 空清單 = 停用缺值警示（脫離 config 獨立執行時行為等同修改前）
    INFERENCE_NA_WARN_PCT = 50.0; INFERENCE_NA_WATCH_COLS = []
    REGIME_EXIT_PARAMS = {}; TS_ACTIVATION_PCT = 10.0; TS_PULLBACK_PCT = -6.0; MIN_HOLD_DAYS = 1
    MKT_PANIC_MA5 = -0.010; MKT_PANIC_BREADTH = 0.30
    ENTRY_BULL_CONFIRM_DAYS = None
    EXIT_REGIME_LAG = 1


def compute_stop_pct(atr_pct) -> float:
    """個股停損趴數，與 trading_sim.py 同一套 ATR 邏輯。
    ATR 有效時：-ATR_STOP_MULTIPLIER × atr_pct × 100，夾 [floor, ceiling]；
    否則退回固定 STOP_LOSS_PCT。"""
    if ATR_STOP_ENABLED and atr_pct is not None and not pd.isna(atr_pct) and float(atr_pct) > 0:
        raw = -ATR_STOP_MULTIPLIER * float(atr_pct) * 100
        return max(ATR_STOP_FLOOR_PCT, min(ATR_STOP_CEILING_PCT, raw))
    return STOP_LOSS_PCT


def load_watchlist_lots() -> list:
    """逐筆載入 Stocks.txt（保留同代號多筆），回傳 lot 清單。"""
    try:
        from scripts.utils import parse_stocks_lots
        return parse_stocks_lots("Stocks.txt")
    except ImportError:
        try:
            from utils import parse_stocks_lots
            return parse_stocks_lots("Stocks.txt")
        except Exception:
            return []


def get_tw_tick_size(price: float) -> float:
    if price < 10:
        return 0.01
    elif price < 50:
        return 0.05
    elif price < 100:
        return 0.1
    elif price < 500:
        return 0.5
    elif price < 1000:
        return 1.0
    else:
        return 5.0


def round_to_tick(price: float) -> float:
    if price <= 0:
        return 0.0
    tick = get_tw_tick_size(price)
    rounded = round(price / tick) * tick
    new_tick = get_tw_tick_size(rounded)
    if new_tick != tick:
        rounded = round(price / new_tick) * new_tick
    return rounded


def main(target_date_str=None):
    if not os.path.exists(DATA_PATH):
        print(f"[錯誤] 找不到特徵檔: {DATA_PATH}。請先執行 auto_pipeline.py -s feature 生成特徵 Parquet 檔。")
        return

    df = pd.read_parquet(DATA_PATH)

    # 確保 date 欄位為 Timestamp 類型以利時間比對與計算
    df["date"] = pd.to_datetime(df["date"])

    # ATR 停損來源欄名（atr_pct 正規別名，舊特徵檔退回 atr<N>_pct）
    try:
        from scripts.utils import get_atr_pct_col
    except ImportError:
        from utils import get_atr_pct_col
    _atr_col = get_atr_pct_col(df)

    # ── 根據 config.py 中的 TRAIN_INDUSTRIES 過濾股票 ──────────────────
    try:
        from scripts.utils import filter_stocks_by_train_industries
        before_cnt = df["stock_id"].nunique()
        df = filter_stocks_by_train_industries(df)
        after_cnt = df["stock_id"].nunique()
        print(f"  [推理過濾] 依 config 產業設定篩選：{before_cnt} → {after_cnt} 檔進行推理")
    except Exception as e:
        print(f"  [警告] 篩選過濾器執行失敗 ({e})，使用全特徵進行推理")
    # ──────────────────────────────────────────────────────────
    
    # 若未在函式引數傳入指定日期，則嘗試從命令列參數解析
    if target_date_str is None:
        import argparse
        parser = argparse.ArgumentParser(description="推理預測")
        parser.add_argument("-d", "--date", type=str, default=None, help="指定推理的基準日期 (格式: YYYYMMDD 或 YYYY-MM-DD)")
        args, _ = parser.parse_known_args()
        target_date_str = args.date

    if target_date_str:
        try:
            target_date = pd.to_datetime(target_date_str)
        except Exception:
            print(f"[錯誤] 日期格式解析失敗 ({target_date_str})，請使用 YYYY-MM-DD 或 YYYYMMDD。")
            return
        
        available_dates = sorted(df["date"].unique())
        available_timestamps = [pd.Timestamp(d) for d in available_dates]
        target_timestamp = pd.Timestamp(target_date)
        
        if target_timestamp not in available_timestamps:
            closes = [d for d in available_timestamps if d <= target_timestamp]
            if not closes:
                print(f"[錯誤] 指定日期 {target_date_str} 之前無資料。")
                print(f"  可用資料日期區間: {min(available_timestamps).strftime('%Y-%m-%d')} ~ {max(available_timestamps).strftime('%Y-%m-%d')}")
                return
            latest_date = closes[-1]
            print(f"  [提示] 找不到指定日期 {target_date_str}，自動對齊至最近交易日: {latest_date.strftime('%Y-%m-%d')}")
        else:
            latest_date = target_timestamp
            print(f"  [指定推理日期] 使用指定日期: {latest_date.strftime('%Y-%m-%d')}")
    else:
        latest_date = pd.Timestamp(df["date"].max())
        print(f"  [最新推理日期] 自動使用最新日期: {latest_date.strftime('%Y-%m-%d')}")
        
    date_str = latest_date.strftime("%Y%m%d")

    # ── 產出品質提醒（供輸出檔標註，避免無人值守時誤讀）──────────────
    #  #4 資料不完整：上游 scraper 觸發 FinMind 額度限制被跳過時，Auto_RUN 會設此環境變數
    data_incomplete = os.environ.get("RUN_DATA_INCOMPLETE") == "1"
    #  #3 前視偏差：以 -d 補跑過去日期時，模型仍是用「全量資料（含該日之後）」訓練，
    #     故此推薦帶有 lookahead，不能當作「當天系統實際會給的建議」。
    #     例外：backtest.py 時光機以「基準日前資料」重訓的 point-in-time 模型呼叫時會設
    #     INFERENCE_RECON_MODE=1，此情境改標「時光機重建」而非前視偏差。
    recon_mode = os.environ.get("INFERENCE_RECON_MODE") == "1"
    is_backfill = (target_date_str is not None) and (latest_date.normalize() < pd.Timestamp.today().normalize())
    quality_notices = []
    if data_incomplete:
        quality_notices.append("   [⚠ 資料不完整] 本次上游下載觸發 FinMind 額度限制被跳過，籌碼/基本面可能為舊值，訊號僅供參考。")
    if is_backfill and recon_mode:
        quality_notices.append("   [時光機重建] 此 log 由 backtest.py 以基準日之前資料重訓的 point-in-time 模型產生"
                               "（非 -d 全量 lookahead 模型），用於補齊漏執行日的紙上驗證紀錄；"
                               "近截斷日標籤仍有極小 lookahead，係近似當日訊號。")
    elif is_backfill:
        quality_notices.append("   [⚠ 前視偏差] 此為 -d 補跑之歷史日期，模型以全量資料訓練（含該日之後），"
                               "帶有 lookahead，不等於當日系統實際會給的建議，請勿用於績效驗證。")
    # 訊號日關鍵特徵缺值檢查：TWSE/FinMind 部分報表盤後分階段發布，推論若跑在
    # 資料齊備之前，特徵會整欄缺值，而模型仍照常輸出分數、不會有任何提示。
    # （2026-09-08 實例：20:04 抓資料、20:07 出預測，但 margin/fini_holding 約 23:06
    #   才發布，fini_holding_pct 與 offset 缺值率 100%。見 config.py § 0.1）
    try:
        _sig_rows = df[df["date"] == latest_date]
        if len(_sig_rows) and INFERENCE_NA_WATCH_COLS:
            _na_hits = []
            for _c in INFERENCE_NA_WATCH_COLS:
                if _c in _sig_rows.columns:
                    _pct = float(_sig_rows[_c].isna().mean()) * 100.0
                    if _pct >= INFERENCE_NA_WARN_PCT:
                        _na_hits.append(f"{_c} {_pct:.0f}%")
            if _na_hits:
                quality_notices.append(
                    f"   [⚠ 訊號日資料不齊] 缺值率超標: {'、'.join(_na_hits)}。"
                    f"推論可能跑在該報表發布之前；分數仍會輸出但可靠度下降，"
                    f"建議待資料補齊後重跑本日推論。")
    except Exception as _e:
        print(f"  [提示] 缺值率檢查略過: {_e}")

    for _n in quality_notices:
        print(_n)

    # 逐筆載入自選／持倉（支援同代號多筆：不同時期／價位買進，各自成本/停損價/買入日）
    lots = load_watchlist_lots()
    if lots:
        watchlist_sids = {lot["stock_id"] for lot in lots}
    else:
        watchlist_sids = set(df["stock_id"].unique().tolist())
    holding_lots = [lot for lot in lots if lot.get("cost") is not None]
    holding_sids = {lot["stock_id"] for lot in holding_lots}
    track_only_sids = watchlist_sids - holding_sids

    # 全體交易日序列（供持股天數計算，與 trading_sim 的 idx 差值同義）
    all_dates_sorted = sorted(pd.Timestamp(d) for d in df["date"].unique())

    df_latest_market = df[df["date"] == latest_date].copy()
    if df_latest_market.empty:
        print("[錯誤] 最新日期無任何股票資料。")
        return

    # ── 市況過濾器：依最新日(D) regime 動態決定隔日買入門檻 (與 trading_sim 同邏輯、無前視) ──
    eff_buy_threshold = BUY_THRESHOLD
    current_regime = "靜態"
    entry_regime = current_regime
    exit_regime = current_regime
    consecutive_bull_days = 0
    momentum_active = False
    try:
        from config import MOMENTUM_BULL_CONFIRM_DAYS
    except ImportError:
        MOMENTUM_BULL_CONFIRM_DAYS = 5
    if REGIME_ADAPTIVE_ENABLED and "market_mean_pct" in df.columns:
        _trend = df.groupby("date")["market_mean_pct"].first().sort_index().rolling(window=REGIME_TREND_WINDOW, min_periods=REGIME_TREND_MIN_PERIODS).mean()
        t20 = _trend.get(latest_date, _trend.iloc[-1] if len(_trend) else 0.0)
        try:
            from scripts.utils import get_regime_label
        except ImportError:
            from utils import get_regime_label
        current_regime = get_regime_label(t20, REGIME_BULL_TREND, REGIME_BEAR_TREND)

        # Hysteresis：往回數連續 Bull 天數（stateless，每日從資料重算，無需跨日持久化）
        # 截至訊號日 D：以 -d 補跑歷史日期時，不可把 D 之後的 regime 算進連續天數
        _trend_clean = _trend.loc[:latest_date].dropna()
        for _t in reversed(_trend_clean.values):
            if get_regime_label(float(_t), REGIME_BULL_TREND, REGIME_BEAR_TREND) == 'Bull':
                consecutive_bull_days += 1
            else:
                break
        momentum_active = (current_regime == 'Bull' and consecutive_bull_days >= MOMENTUM_BULL_CONFIRM_DAYS)

        # 出場 regime 遲滯（與 trading_sim.py 的 _exit_regime 同一套狀態機）：切入 Bull 立即生效，
        # 切出需連續 EXIT_REGIME_LAG 天非 Bull 才換。從歷史逐日重放至訊號日 D（stateless）。
        _exit_lag = int(EXIT_REGIME_LAG) if EXIT_REGIME_LAG else 1
        _non_bull_streak = 0
        exit_regime = 'Sideways'
        for _t in _trend_clean.loc[:latest_date].values:
            _lbl = get_regime_label(float(_t), REGIME_BULL_TREND, REGIME_BEAR_TREND)
            if _lbl == 'Bull':
                _non_bull_streak = 0
                exit_regime = 'Bull'
            else:
                _non_bull_streak += 1
                if _non_bull_streak >= _exit_lag:
                    exit_regime = _lbl

        # 進場端 Bull 確認（config.ENTRY_BULL_CONFIRM_DAYS，與 trading_sim.py 對齊）：
        # Bull 未連續滿 N 天前，進場端（買入門檻／檔數上限／breadth 紅燈豁免）視同 Sideways；
        # 出場端（REGIME_EXIT_PARAMS 仍用 current_regime）與動能混合不受影響。
        entry_regime = current_regime
        if ENTRY_BULL_CONFIRM_DAYS and current_regime == 'Bull' and consecutive_bull_days < ENTRY_BULL_CONFIRM_DAYS:
            entry_regime = 'Sideways'
        eff_buy_threshold = REGIME_BUY_THRESHOLD.get(entry_regime, BUY_THRESHOLD)

        # 大盤避險紅燈 (鏡像 trading_sim.py:389-397；無前視，用最新日 D 的 ma5/breadth 決定隔日進場)。
        # 修正前 inference 缺此邏輯，導致 panic 日仍推薦買入、與 trading_sim 回測脫節 (約 16.7% 交易日)。
        _mkt_ma5 = df.groupby("date")["market_mean_pct"].first().sort_index().rolling(5, min_periods=1).mean().get(latest_date, 0.0)
        _mkt_breadth = (df_latest_market["market_breadth_pct"].iloc[0]
                        if "market_breadth_pct" in df_latest_market.columns else 1.0)
        _panic_reason = None
        if _mkt_ma5 < MKT_PANIC_MA5:
            _panic_reason = f"大盤5日均報酬 {_mkt_ma5*100:+.2f}% < 門檻 {MKT_PANIC_MA5*100:+.2f}%"
        elif _mkt_breadth < MKT_PANIC_BREADTH and entry_regime != "Bull":
            _panic_reason = f"上漲家數比 {_mkt_breadth*100:.1f}% < 門檻 {MKT_PANIC_BREADTH*100:.1f}% (非Bull)"
        if _panic_reason:
            eff_buy_threshold = 99.0
            print(f"  [風控警示] 觸發大盤避險紅燈！{_panic_reason}，隔日暫停任何新進場。")

        _momentum_status = (
            f"✅ 啟用 (30/70 RS_20d，連續第 {consecutive_bull_days} 天)"
            if momentum_active else
            f"⏳ 確認中 (Bull {consecutive_bull_days}/{MOMENTUM_BULL_CONFIRM_DAYS} 天，純模型排序)"
            if current_regime == 'Bull' else
            "❌ 關閉 (非 Bull，純模型排序)"
        )
        _confirm_note = (f" | 進場端視同 Sideways (Bull 確認 {consecutive_bull_days}/{ENTRY_BULL_CONFIRM_DAYS} 天)"
                         if entry_regime != current_regime else "")
        _exit_note = (f" | 出場參數沿用 {exit_regime}（遲滯 {_non_bull_streak}/{_exit_lag} 天）"
                      if exit_regime != current_regime else "")
        print(f"  [市況過濾器] regime={current_regime} (t20={t20:+.4f}) | 買入門檻={eff_buy_threshold:.1f}%{_confirm_note} | 動能混合: {_momentum_status}{_exit_note}")

    target_cols = ["next_ret_1", "next_ret_2", "next_ret_3"]
    ignore_cols = ["stock_id", "date"] + target_cols

    feature_cols_path = os.path.join(MODEL_DIR, "feature_cols.json")
    if os.path.exists(feature_cols_path):
        with open(feature_cols_path, "r", encoding="utf-8") as f:
            feature_cols = json.load(f)
        # 生產不每日重訓（CLAUDE.md §4.5 #9），模型的 feature_cols 不會再跟著特徵程式自動更新；
        # 特徵檔若缺模型要的欄位，下方 reindex 會靜默補成 NaN、預測失真卻不報錯 → 直接中止。
        _missing_cols = [c for c in feature_cols if c not in df_latest_market.columns]
        if _missing_cols:
            print(f"\n[錯誤] 特徵檔缺少模型需要的 {len(_missing_cols)} 個欄位：{_missing_cols[:10]}")
            print("       特徵程式／特徵檔與 models/ 不一致（常見原因：改了特徵程式的欄名）。")
            print("       確定要換模型時，手動執行 python auto_pipeline.py -s train，並先走把關（CLAUDE.md §4.5 #9）。")
            sys.exit(1)
    else:
        numeric_cols = df_latest_market.select_dtypes(include=[np.number, bool]).columns
        feature_cols = [c for c in numeric_cols if c not in ignore_cols]

    X_latest_market = df_latest_market.reindex(columns=feature_cols).astype(np.float32)
    results_market = df_latest_market[["stock_id"]].copy()
    results_market["close"] = df_latest_market["close"].values if "close" in df_latest_market.columns else 0.0
    # 帶入 ATR 百分比供動態停損判定（與 trading_sim.py 同一套邏輯）
    results_market["atr_pct"] = (df_latest_market[_atr_col].values
                                 if (_atr_col and _atr_col in df_latest_market.columns) else np.nan)
    # 動能混合排序需要 RS_20d（與 trading_sim 的 buy_candidates 同源）；少了它動能混合會永遠不生效
    results_market["RS_20d"] = (df_latest_market["RS_20d"].values
                                if "RS_20d" in df_latest_market.columns else np.nan)

    for days in [1, 2, 3]:
        model_path = os.path.join(MODEL_DIR, f"lgbm_model_{days}.txt")
        if not os.path.exists(model_path):
            print(f"[錯誤] 找不到模型 {model_path}。請先執行 auto_pipeline.py -s train 訓練並儲存模型。")
            return
        model = lgb.Booster(model_file=model_path)
        preds = model.predict(X_latest_market)

        if len(preds.shape) == 2 and preds.shape[1] == 3:
            prob_strong = preds[:, 2]
            prob_weak   = preds[:, 0]
        else:
            print(f"[錯誤] 模型輸出格式不符，預期 3 類別！")
            return

        net_score = prob_strong - prob_weak
        results_market[f"Day{days}_net"]  = net_score * 100
        results_market[f"Day{days}_weak"] = prob_weak * 100

    stock_names = {}
    etf_set = set()
    cat_path = os.path.join(BASE_DIR, "scripts", "stock_categories.json")
    if os.path.exists(cat_path):
        try:
            with open(cat_path, "r", encoding="utf-8") as f:
                categories = json.load(f)
            for cat, stocks in categories.items():
                for sid, sname in stocks.items():
                    stock_names[str(sid)] = sname
            etf_set = set(str(k) for k in categories.get("ETF", {}).keys())
        except Exception:
            pass

    results_watchlist = (
        results_market[results_market["stock_id"].isin(watchlist_sids)]
        .copy()
        .sort_values("Day1_net", ascending=False)
        .reset_index(drop=True)
    )

    results_top5    = results_market.sort_values("Day1_net", ascending=False).head(5).reset_index(drop=True)
    results_bottom5 = results_market.sort_values("Day1_net", ascending=True ).head(5).reset_index(drop=True)

    factors_file = os.path.join(BASE_DIR, "configs", "best_factors.json")
    factors_info = "  [因子參數] 未找到最佳化參數，使用系統預設值"
    if os.path.exists(factors_file):
        try:
            with open(factors_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            p = data.get("best_params_for_run_feature_engineering", {})
            factors_info = f"  [因子參數] MA={p.get('MA_WINDOWS')} | RSI={p.get('RSI_PERIOD')} | ATR={p.get('ATR_PERIOD')} | KD={p.get('KD_PERIOD')} | MACD={p.get('MACD_FAST')}/{p.get('MACD_SLOW')}/{p.get('MACD_SIGNAL')} | Boll={p.get('BOLL_WINDOW')}/{p.get('BOLL_STD_MULT')} | VolMA={p.get('VOL_MA_WINDOW')} | Chips={p.get('CHIPS_SUM_WINDOWS')}"
        except Exception:
            pass

    output_lines = []

    # 產出品質提醒置於檔案最前，確保雲端/手機端讀取時第一眼可見
    if quality_notices:
        output_lines.append("=" * 90)
        output_lines.extend(quality_notices)
        output_lines.append("=" * 90)

    stocks_file = os.path.join(BASE_DIR, "Stocks.txt")
    has_real_watchlist = os.path.exists(stocks_file) and os.path.getsize(stocks_file) > 0
    
    if has_real_watchlist:
        output_lines.append("\n" + "=" * 108)
        output_lines.append(f"   [持倉與自選追蹤表] 預測基準日: {latest_date.date()}")
        output_lines.append("=" * 108)
        output_lines.append(
            f"{'排名':<3} | {'類型':<2} | {'股票 (代號+名稱)':<14} | {'收盤價':<6} | "
            f"{'D1多空':<6} | {'D2多空':<6} | {'D3多空':<6} | {'買進成本':<6} | {'持股股數':<6} | {'損益%':<6} | {'出場損益':<8} | {'趨勢'}"
        )
        output_lines.append("-" * 108)

        # 每檔一列市場預測；持倉同代號多筆 → 每筆各一列（各自成本/損益）。依 D1 多空排序。
        market_by_sid = {r.stock_id: r for r in results_watchlist.itertuples()}
        display_items = []  # (day1_net_for_sort, market_row, lot_or_None)
        for lot in holding_lots:
            mr = market_by_sid.get(lot["stock_id"])
            if mr is not None:
                display_items.append((mr.Day1_net, mr, lot))
        for sid in track_only_sids:
            mr = market_by_sid.get(sid)
            if mr is not None:
                display_items.append((mr.Day1_net, mr, None))
        display_items.sort(key=lambda x: x[0], reverse=True)

        for i, (_d1sort, row, lot) in enumerate(display_items, start=1):
            sid        = row.stock_id
            close_p    = row.close
            d1, d2, d3 = row.Day1_net, row.Day2_net, row.Day3_net
            cname      = stock_names.get(sid, "")
            disp_name  = f"{sid} {cname}"

            d1_s = f"{d1:+.1f}%"
            d2_s = f"{d2:+.1f}%"
            d3_s = f"{d3:+.1f}%"

            is_holding = lot is not None
            type_s = "持倉" if is_holding else "自選"

            cost   = lot.get("cost") if lot else None
            shares = lot.get("shares") if lot else None

            pnl_pct = 0.0
            pnl_amt = 0.0
            
            if is_holding and cost and cost > 0:
                actual_cost = cost * (1 + FEE_RATE)
                pnl_pct     = (close_p - actual_cost) / actual_cost * 100
                cost_s      = f"{cost:.2f}"
                pnl_s       = f"{pnl_pct:+.1f}%"
                
                if shares and shares > 0:
                    shares_s = f"{shares:,}"
                    invested_amt = cost * shares * (1 + FEE_RATE)
                    current_val = close_p * shares * (1 - FEE_RATE - TAX_RATE)
                    pnl_amt = current_val - invested_amt
                    pnl_amt_s = f"{pnl_amt:+.0f}"
                else:
                    shares_s = "  --  "
                    pnl_amt_s = "   --   "
            else:
                cost_s = "  --  "
                shares_s = "  --  "
                pnl_s  = "  --  "
                pnl_amt_s = "   --   "

            if   d1 > 12 and d2 > 8:   trend = "強勢多"
            elif d1 > 5  and d2 > 0:   trend = "偏多"
            elif d1 < -15 and d2 < -15: trend = "極空"
            elif d1 < -5  and d2 < -5:  trend = "偏空"
            elif d1 > 8  and d3 < 0:   trend = "短多"
            else:                        trend = "震盪"

            output_lines.append(
                f" {i:<3} | {type_s:<2} | {disp_name:<18} | {close_p:>6.2f} | "
                f"{d1_s:>6} | {d2_s:>6} | {d3_s:>6} | "
                f"{cost_s:>6} | {shares_s:>6} | {pnl_s:>6} | {pnl_amt_s:>8} |  {trend}"
            )

        output_lines.append("=" * 108)
    else:
        output_lines.append("\n" + "=" * 90)
        output_lines.append("   [提示] 目前為全市場掃描。可在 Stocks.txt 中填寫「代號,買入價,股數」啟用損益追蹤。")
        output_lines.append("=" * 90)

    # 出場用 regime 參數（與 trading_sim 對齊：採遲滯後的 exit_regime）
    _exit_re = REGIME_EXIT_PARAMS.get(exit_regime, {})
    _exit_sell_thr = _exit_re.get('sell_threshold', SELL_THRESHOLD)
    _exit_ts_act   = _exit_re.get('ts_activation',  TS_ACTIVATION_PCT)
    _exit_ts_pull  = _exit_re.get('ts_pullback',    TS_PULLBACK_PCT)
    _exit_min_hold = _exit_re.get('min_hold_days',  MIN_HOLD_DAYS)
    _latest_idx = all_dates_sorted.index(latest_date) if latest_date in all_dates_sorted else len(all_dates_sorted) - 1

    # 逐筆（lot）判定出場：同代號多筆時各以自己的成本／鎖定停損價／買入日獨立判斷
    sells_list = []
    sold_idx = set()
    stop_corrections = []
    for _li, lot in enumerate(holding_lots):
        sid = lot["stock_id"]
        cost = lot.get("cost")
        row_match = results_market[results_market["stock_id"] == sid]
        if row_match.empty:
            continue
        row = row_match.iloc[0]
        d3 = row["Day3_net"]
        close_p = row["close"]
        reasons = []
        hold_factor = 1.0   # 買入日之後的除權息累積係數（需填買入日）

        # 解析此筆的買入日期（第 5 欄）→ 對齊交易日、算持股天數。未填則 held_days=None
        _bd_raw = lot.get("buy_date")
        held_days = None
        buy_ts_aligned = None
        if _bd_raw:
            try:
                _bd_ts = pd.Timestamp(pd.to_datetime(_bd_raw))
                _prior = [d for d in all_dates_sorted if d <= _bd_ts]
                if _prior:
                    buy_ts_aligned = _prior[-1]
                    # 以「明日（賣出執行日）」計，與 trading_sim 的 idx_today - buy_idx 同義；
                    # 訊號日 D 本身比執行日早一天，故 +1，否則 D3／移動止盈出場會比回測晚一天
                    held_days = _latest_idx + 1 - all_dates_sorted.index(buy_ts_aligned)
            except Exception:
                held_days = None

        # 除權息調整：成本、鎖定停損價、歷史高點換算到今日價格基準，避免把除息跳空當成虧損（同 trading_sim）
        if buy_ts_aligned is not None and "ex_factor" in df.columns:
            _ex_hist = df[(df["stock_id"] == sid) & (df["date"] > buy_ts_aligned) & (df["date"] <= latest_date)].sort_values("date")
            hold_factor = float(_ex_hist["ex_factor"].fillna(1.0).prod())
            if cost:
                cost = cost * hold_factor

        # D3 轉弱：有買入日 → 須滿 MIN_HOLD_DAYS 才建議賣（對齊 trading_sim）；未填 → 維持原本無視天數
        if d3 < _exit_sell_thr and (held_days is None or held_days >= _exit_min_hold):
            _hold_note = f"，明日持股滿{held_days}天" if held_days is not None else ""
            reasons.append(f"D3轉弱({d3:+.1f}%{_hold_note})")

        # 移動止盈：僅在有買入日且滿 MIN_HOLD_DAYS 時判定（需買入日後最高收盤）
        if held_days is not None and held_days >= _exit_min_hold and cost and cost > 0 and buy_ts_aligned is not None:
            actual_cost = cost * (1 + FEE_RATE)
            _hist = df[(df["stock_id"] == sid) & (df["date"] >= buy_ts_aligned) & (df["date"] <= latest_date)]
            _hist_close = _hist.sort_values("date")["close"]
            if "ex_factor" in _hist.columns and not _hist.empty:
                _cum = _hist.sort_values("date")["ex_factor"].fillna(1.0).cumprod()
                _hist_close = _hist_close * (_cum.iloc[-1] / _cum)
            _max_close = float(_hist_close.max()) if not _hist.empty else close_p
            if _max_close >= actual_cost * (1.0 + _exit_ts_act / 100.0):
                _ts_line = _max_close * (1.0 + _exit_ts_pull / 100.0)
                if close_p <= _ts_line:
                    reasons.append(f"移動止盈(高{_max_close:.2f}回撤{abs(_exit_ts_pull):g}%→{_ts_line:.2f})")

        # 停損（不受持股天數限制，與 trading_sim 一致），採此筆自己的鎖定停損價／成本
        stored_stop = lot.get("stop_price")
        if stored_stop:
            stored_stop = stored_stop * hold_factor
        pnl_pct = 0.0
        if cost and cost > 0:
            actual_cost = cost * (1 + FEE_RATE)
            pnl_pct = (close_p - actual_cost) / actual_cost * 100
        # 第 4 欄防呆：手動填的停損價若低於「買入日鎖定 ATR 停損價」重算值，自動上修後判定
        # （重算＝成本×(1+手續費)×(1+訊號日 ATR 停損%)，與 trading_sim 鎖定邏輯一致；需填買入日）
        if stored_stop and stored_stop > 0 and cost and cost > 0 and buy_ts_aligned is not None:
            _sig_hist = df[(df["stock_id"] == sid) & (df["date"] < buy_ts_aligned)]
            if not _sig_hist.empty and _atr_col and _atr_col in _sig_hist.columns:
                _lock_pct = compute_stop_pct(_sig_hist.sort_values("date").iloc[-1][_atr_col])
                _lock_stop = round_to_tick(cost * (1 + FEE_RATE) * (1 + _lock_pct / 100.0))
                if _lock_stop > 0 and stored_stop < _lock_stop:
                    stop_corrections.append(
                        f"     [上修] {sid:<5} {stock_names.get(sid, ''):<5} 第4欄 {lot['stop_price']:.2f} -> {round_to_tick(_lock_stop / hold_factor):.2f} (買入日鎖定 ATR 停損 {_lock_pct:+.1f}%)"
                    )
                    stored_stop = _lock_stop
        if stored_stop and stored_stop > 0:
            # 優先：買入日鎖定的 ATR 停損價（此筆第 4 欄），最精確、不隨當日 ATR 漂移。
            if close_p <= stored_stop:
                reasons.append(f"停損(收 {close_p:.2f} <= 鎖定 {stored_stop:.2f})")
        elif cost and cost > 0:
            # 退回：未記錄停損價時，以當日 ATR 近似（snapshot 無買入日 ATR），
            # 夾 floor/ceiling，與 trading_sim.py 計算一致；ATR 無效時退回固定 STOP_LOSS_PCT。
            _stop_pct = compute_stop_pct(row.get("atr_pct"))
            if pnl_pct <= _stop_pct:
                reasons.append(f"停損({pnl_pct:.1f}% <= {_stop_pct:.1f}%)")
        if reasons:
            _lot_tag = []
            if cost and cost > 0:
                _lot_tag.append(f"成本{lot['cost']:.2f}")
            if _bd_raw:
                _lot_tag.append(f"買入{_bd_raw}")
            sells_list.append({
                "stock_id": sid,
                "name": stock_names.get(sid, ""),
                "close": close_p,
                "lot_desc": f"（{'/'.join(_lot_tag)}）" if _lot_tag else "",
                "reason": "、".join(reasons)
            })
            sold_idx.add(_li)

    sold_sids = {x["stock_id"] for x in sells_list}
    remaining_lots = [lot for i, lot in enumerate(holding_lots) if i not in sold_idx]
    remaining_hold_sids = {lot["stock_id"] for lot in remaining_lots}
    current_hold_count = len(holding_lots)
    sells_count = len(sells_list)
    remaining_hold_count = len(remaining_lots)
    # 市況降檔：與 trading_sim.py 的 eff_max_positions 對齊（震盪/空頭時減少持倉上限以降曝險）
    # 進場端 Bull 確認生效時用 entry_regime（未確認的 Bull 沿用 Sideways 檔數上限）
    if REGIME_ADAPTIVE_ENABLED and entry_regime in REGIME_MAX_POSITIONS:
        eff_max_positions = REGIME_MAX_POSITIONS.get(entry_regime, MAX_POSITIONS)
    else:
        eff_max_positions = MAX_POSITIONS
    available_slots = max(0, eff_max_positions - remaining_hold_count)



    if stop_corrections:
        output_lines.append("   [停損價自動上修] Stocks.txt 第4欄低於系統鎖定停損價，已依買入日 ATR 重算判定 (請同步更新檔案):")
        output_lines.extend(stop_corrections)
        output_lines.append("-" * 90)
    output_lines.append("   明日建議賣出掛單 (開盤賣出釋出倉位):")
    if sells_list:
        for item in sells_list:
            output_lines.append(f"     賣出 -> {item['stock_id']:<5} {item['name']:<5}{item['lot_desc']} (收盤 {item['close']:.2f} | 原因: {item['reason']})")
    else:
        output_lines.append("    [v] 目前無持倉股觸發賣出/停損訊號")
    output_lines.append("-" * 90)

    output_lines.append(f"   明日建議買進掛單 (持倉:{current_hold_count}筆 -> 開盤剩餘:{remaining_hold_count}筆 | 需填補空位:{available_slots} 檔):")

    buy_cond = (
        (results_market["Day1_net"] >= eff_buy_threshold) &
        (~results_market["stock_id"].isin(remaining_hold_sids)) &
        (~results_market["stock_id"].isin(sold_sids)) &
        (~results_market["stock_id"].astype(str).isin(etf_set))
    )
    # Hysteresis 動能混合：連續 Bull 確認後才用 RS_20d 重排序（與 trading_sim 邏輯一致）
    if momentum_active and results_market["RS_20d"].notna().any():
        # 百分位排名的母體＝「開盤後仍持有」以外的全部股票，且在門檻過濾之前計算，
        # 與 trading_sim 對 prev_data[~持倉] 排名一致
        _pool = ~results_market["stock_id"].isin(remaining_hold_sids)
        _rs_rank = results_market.loc[_pool, "RS_20d"].rank(pct=True, na_option='bottom') * 100
        results_market = results_market.copy()
        results_market["_sort_score"] = 0.30 * results_market["Day1_net"] + 0.70 * _rs_rank
        buy_candidates = results_market[buy_cond].sort_values("_sort_score", ascending=False).head(5)
    else:
        buy_candidates = results_market[buy_cond].sort_values("Day1_net", ascending=False).head(5)
    
    if buy_candidates.empty:
        output_lines.append("     全市場無符合條件之標的")
    else:
        for idx, row in enumerate(buy_candidates.itertuples(), start=1):
            sid   = str(row.stock_id)
            cname = stock_names.get(sid, "")
            d1    = row.Day1_net
            d3    = row.Day3_net
            close_p = row.close
            
            # 掛單加價：與 trading_sim.py 對齊——ORDER_MARKUP_PCT 非 None 時用固定值
            # （負數=折價逢低買進），為 None 才依 D1 信心動態加價。
            if ORDER_MARKUP_PCT is not None:
                target_pct = ORDER_MARKUP_PCT
            elif d1 >= ORDER_MARKUP_HIGH_SCORE:
                target_pct = ORDER_MARKUP_HIGH_PCT
            elif d1 >= ORDER_MARKUP_MID_SCORE:
                target_pct = ORDER_MARKUP_MID_PCT
            else:
                target_pct = ORDER_MARKUP_LOW_PCT

            raw_target_price = close_p * (1 + target_pct / 100.0)
            target_price = round_to_tick(raw_target_price)

            # 買入日鎖定的 ATR 停損價：以掛單價為成本基準 × (1+手續費) × (1+停損%)，對齊 Tick。
            # 成交後請把此價填入 Stocks.txt 第 4 欄（代號,成本,股數,停損價）。
            _stop_pct = compute_stop_pct(getattr(row, "atr_pct", None))
            stop_price = round_to_tick(target_price * (1 + FEE_RATE) * (1 + _stop_pct / 100.0))

            tag = "[優先買進]" if (available_slots > 0 and idx <= available_slots) else "[觀察遞補]"
            output_lines.append(
                f"    {tag} 第 {idx} 檔 -> {sid:<5} {cname:<5} (收盤 {close_p:>6.2f} | D1 {d1:>+5.1f}% | D3 {d3:>+5.1f}% | 建議掛 {target_pct:+.1f}% -> {target_price:>6.2f} | ATR停損 {stop_price:>6.2f}[{_stop_pct:+.1f}%])"
            )

    output_lines.append("-" * 90)

    if has_real_watchlist and len(track_only_sids) > 0:
        track_buys_df = results_watchlist[
            (results_watchlist["stock_id"].isin(track_only_sids)) &
            (results_watchlist["Day1_net"] >= eff_buy_threshold)
        ]
        if not track_buys_df.empty:
            output_lines.append(f"   自選追蹤強勢股已達買進門檻 (D1 >= {eff_buy_threshold:+.1f}%):")
            for row in track_buys_df.itertuples():
                sid   = str(row.stock_id)
                cname = stock_names.get(sid, "")
                d1    = row.Day1_net
                output_lines.append(f"     {sid:<5} {cname:<5} (D1 {d1:>+5.1f}%)")
            output_lines.append("-" * 90)

    buy_sids = [str(x) for x in buy_candidates["stock_id"].tolist()]
    top5_sids = [str(x) for x in results_top5["stock_id"].tolist()]
    if set(buy_sids) == set(top5_sids):
        output_lines.append("   全市場強勢 Top-5: (與上方建議買進清單相同，已合併顯示)")
    else:
        output_lines.append("   全市場強勢 Top-5:")
        for i, row in enumerate(results_top5.itertuples(), 1):
            sid   = str(row.stock_id)
            cname = stock_names.get(sid, "")
            output_lines.append(f"    {i}. {sid:<5} {cname:<5} (收盤 {row.close:>6.2f} | D1 {row.Day1_net:>+5.1f}% | D3 {row.Day3_net:>+5.1f}%)")

    output_lines.append("")
    output_lines.append("   全市場弱勢 Bottom-5 (建議避開):")
    for i, row in enumerate(results_bottom5.itertuples(), 1):
        sid   = str(row.stock_id)
        cname = stock_names.get(sid, "")
        output_lines.append(f"    {i}. {sid:<5} {cname:<5} (收盤 {row.close:>6.2f} | D1 {row.Day1_net:>+5.1f}% | D3 {row.Day3_net:>+5.1f}%)")

    output_lines.append("=" * 90)
    output_lines.append(factors_info)
    output_lines.append("=" * 90)
    output_lines.append("  [聲明] 本預測僅供研究參考，不構成實際投資建議。")

    final_output = "\n".join(output_lines)
    print(final_output)

    pred_dir = os.path.join(BASE_DIR, "predictions")
    os.makedirs(pred_dir, exist_ok=True)
    out_file = os.path.join(pred_dir, f"prediction_{date_str}.txt")
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(final_output)
    print(f"\n  [儲存] 本次預測結果已存檔至: {out_file}")


if __name__ == "__main__":
    main()
