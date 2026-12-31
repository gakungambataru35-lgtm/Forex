# ============================================================
#  SHARED STRATEGY MODULE: Dual-Regime 4H Signal & Risk Rules
#  forex_bot / strategy.py
#
#  Used by both:
#    • 15_dual_regime_backtest.py  (historical 4H simulation)
#    • 09_live_paper_trader.py     (live / paper multi-pair loop)
#
#  Keeping indicators, signal conditions, and SL/TP sizing in one
#  module guarantees 100% parity between backtest and live runs.
# ============================================================

import pandas as pd
import ta

# ----------------------------------------------------------
# SHARED STRATEGY PARAMETERS
# ----------------------------------------------------------
FAST_EMA           = 9
SLOW_EMA           = 21
TREND_EMA          = 200
RSI_PERIOD         = 14
ATR_PERIOD         = 14
ADX_PERIOD         = 14
BB_PERIOD          = 20
BB_STD             = 2.0

TREND_ADX_MIN      = 22.0
MR_ADX_MAX         = 20.0

TREND_RSI_LONG_MAX  = 68.0
TREND_RSI_SHORT_MIN = 32.0
MR_RSI_LONG_MAX     = 32.0
MR_RSI_SHORT_MIN    = 68.0

TREND_SL_ATR       = 1.2
TREND_TP_ATR       = 2.8
MR_SL_ATR          = 1.5
MR_TP_MIN_RR       = 1.1


def resample_to_4h(hourly_df):
    """Aggregate 1-Hour OHLC candles into clean 4-Hour OHLC candles."""
    return hourly_df.resample("4h").agg({
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
    }).dropna()


def add_indicators(df):
    """Add EMAs, RSI, ATR, ADX, Bollinger Bands, and previous EMA columns."""
    d = df.copy()
    close = d["Close"].astype(float)
    high  = d["High"].astype(float)
    low   = d["Low"].astype(float)

    d["Fast"]  = ta.trend.ema_indicator(close, window=FAST_EMA)
    d["Slow"]  = ta.trend.ema_indicator(close, window=SLOW_EMA)
    d["Trend"] = ta.trend.ema_indicator(close, window=TREND_EMA)
    d["RSI"]   = ta.momentum.rsi(close, window=RSI_PERIOD)
    d["ATR"]   = ta.volatility.average_true_range(high, low, close, window=ATR_PERIOD)
    d["ADX"]   = ta.trend.adx(high, low, close, window=ADX_PERIOD)

    bb = ta.volatility.BollingerBands(close, window=BB_PERIOD, window_dev=BB_STD)
    d["BB_High"] = bb.bollinger_hband()
    d["BB_Mid"]  = bb.bollinger_mavg()
    d["BB_Low"]  = bb.bollinger_lband()

    d = d.dropna().copy()
    d["prev_Fast"] = d["Fast"].shift(1)
    d["prev_Slow"] = d["Slow"].shift(1)
    return d


def add_dual_regime_signals(df):
    """
    Compute indicators and label vectorized Trend_Sig and MR_Sig columns.
    Used by 15_dual_regime_backtest.py.
    """
    d = add_indicators(df)

    # Trend signals (ADX >= 22)
    d["Trend_Sig"] = "HOLD"
    trend_long = (
        (d["ADX"] >= TREND_ADX_MIN) &
        (d["Fast"] > d["Slow"]) &
        (d["prev_Fast"] <= d["prev_Slow"]) &
        (d["Close"] > d["Trend"]) &
        (d["RSI"] < TREND_RSI_LONG_MAX)
    )
    trend_short = (
        (d["ADX"] >= TREND_ADX_MIN) &
        (d["Fast"] < d["Slow"]) &
        (d["prev_Fast"] >= d["prev_Slow"]) &
        (d["Close"] < d["Trend"]) &
        (d["RSI"] > TREND_RSI_SHORT_MIN)
    )
    d.loc[trend_long, "Trend_Sig"]  = "BUY_LONG"
    d.loc[trend_short, "Trend_Sig"] = "SELL_SHORT"

    # Mean-Reversion signals (ADX < 20)
    d["MR_Sig"] = "HOLD"
    mr_long  = (d["ADX"] < MR_ADX_MAX) & (d["Close"] <= d["BB_Low"]) & (d["RSI"] < MR_RSI_LONG_MAX)
    mr_short = (d["ADX"] < MR_ADX_MAX) & (d["Close"] >= d["BB_High"]) & (d["RSI"] > MR_RSI_SHORT_MIN)
    d.loc[mr_long, "MR_Sig"]  = "BUY_LONG"
    d.loc[mr_short, "MR_Sig"] = "SELL_SHORT"
    return d


def calculate_sl_tp_distances(engine, atr, bb_mid, entry_price, min_sl_dist):
    """
    Return (sl_dist, tp_dist) in price units for the given regime engine.
    Shared by both backtest and live execution.
    """
    if engine == "TREND":
        sl_dist = max(atr * TREND_SL_ATR, min_sl_dist)
        tp_dist = sl_dist * (TREND_TP_ATR / TREND_SL_ATR)
        return sl_dist, tp_dist

    # Mean reversion: target snapback to BB_Mid (at least 1.1x SL distance)
    sl_dist = max(atr * MR_SL_ATR, min_sl_dist)
    dist_to_mid = abs(float(bb_mid) - float(entry_price))
    tp_dist = max(dist_to_mid, sl_dist * MR_TP_MIN_RR)
    return sl_dist, tp_dist


def evaluate_dual_regime_signal(prev_bar, closed_bar, live_price, min_sl_dist):
    """
    Evaluate Trend (ADX >= 22) and Mean-Reversion (ADX < 20) rules on a closed 4H bar.
    Returns (engine, side, sl, tp, status_note).
    Used by 09_live_paper_trader.py.
    """
    adx     = float(closed_bar["ADX"])
    rsi     = float(closed_bar["RSI"])
    atr     = float(closed_bar["ATR"])
    close_p = float(closed_bar["Close"])
    bb_mid  = float(closed_bar["BB_Mid"])

    # --- Engine 1: Trend Following (ADX >= 22) ---
    if adx >= TREND_ADX_MIN:
        cross_up   = (prev_bar["Fast"] <= prev_bar["Slow"]) and (closed_bar["Fast"] > closed_bar["Slow"])
        cross_down = (prev_bar["Fast"] >= prev_bar["Slow"]) and (closed_bar["Fast"] < closed_bar["Slow"])
        sl_dist, tp_dist = calculate_sl_tp_distances("TREND", atr, bb_mid, live_price, min_sl_dist)

        if cross_up and (close_p > float(closed_bar["Trend"])) and (rsi < TREND_RSI_LONG_MAX):
            return "TREND", "LONG", live_price - sl_dist, live_price + tp_dist, "TREND BUY signal"
        if cross_down and (close_p < float(closed_bar["Trend"])) and (rsi > TREND_RSI_SHORT_MIN):
            return "TREND", "SHORT", live_price + sl_dist, live_price - tp_dist, "TREND SELL signal"
        return None, None, None, None, f"TREND (ADX {adx:.1f}) — no crossover"

    # --- Engine 2: Mean Reversion (ADX < 20) ---
    if adx < MR_ADX_MAX:
        sl_dist, tp_dist = calculate_sl_tp_distances("MEAN_REV", atr, bb_mid, live_price, min_sl_dist)

        if (close_p <= float(closed_bar["BB_Low"])) and (rsi < MR_RSI_LONG_MAX):
            return "MEAN_REV", "LONG", live_price - sl_dist, live_price + tp_dist, "MEAN-REV oversold BUY"
        if (close_p >= float(closed_bar["BB_High"])) and (rsi > MR_RSI_SHORT_MIN):
            return "MEAN_REV", "SHORT", live_price + sl_dist, live_price - tp_dist, "MEAN-REV overbought SELL"
        return None, None, None, None, f"RANGING (ADX {adx:.1f}) — inside BB"

    return None, None, None, None, f"NEUTRAL (ADX {adx:.1f}) — waiting"
