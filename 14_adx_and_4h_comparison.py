# ============================================================
#  SCRIPT 14: ADX Trend-Strength Filter & 4-Hour Timeframe Test
#  forex_bot / 14_adx_and_4h_comparison.py
#
#  WHY THIS EXPERIMENT MATTERS:
#    In Script 10, 1-Hour trading paid -$1,645 in spread costs
#    across 244 trades, and choppy sideways periods hurt the
#    recent out-of-sample window (-6.71% in Script 13).
#
#    Here we test two classic quant fixes side-by-side:
#      1. ADX Filter (ADX >= 22): Average Directional Index
#         measures TREND STRENGTH (not direction). Skipping trades
#         when ADX < 22 keeps us out of sideways chop.
#      2. 4-Hour (4H) Candles: Resampling 1H bars into 4H gives
#         larger ATR swings, fewer false signals, and far less
#         drag from the 1.0-pip broker spread.
# ============================================================

import os
import pandas as pd
import numpy as np
import ta
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

CSV_FILE = "data/EURUSD_1h.csv"
os.makedirs("results", exist_ok=True)

STARTING_CAPITAL = 10_000.0
RISK_PER_TRADE   = 0.0075
SL_ATR           = 1.2
TP_ATR           = 2.8
MIN_SL_PIPS      = 0.0008   # 8 pips minimum stop
SPREAD_PIPS      = 1.0      # Realistic 1.0 pip EUR/USD spread
PIP_SIZE         = 0.0001
ADX_THRESHOLD    = 22.0


def load_hourly_data(path):
    """Load 1-hour OHLC CSV cleanly."""
    try:
        raw = pd.read_csv(path, index_col=0, parse_dates=True, header=[0, 1])
        raw.columns = raw.columns.get_level_values(0)
    except Exception:
        raw = pd.read_csv(path, index_col=0, parse_dates=True)

    raw = raw.loc[:, ~raw.columns.duplicated()].copy()
    raw.index = pd.to_datetime(raw.index, utc=True)
    for col in ["Open", "High", "Low", "Close"]:
        raw[col] = raw[col].astype(float)
    return raw.dropna()


def resample_to_4h(hourly_df):
    """Aggregate 1-Hour OHLC candles into clean 4-Hour candles."""
    ohlc = hourly_df.resample("4h").agg({
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
    }).dropna()
    return ohlc


def prepare_signals(df, use_adx=False, use_session_filter=True):
    """Compute EMAs, RSI, ATR, ADX and generate LONG/SHORT signals."""
    d = df.copy()
    close, high, low = d["Close"], d["High"], d["Low"]

    d["Fast"]  = ta.trend.ema_indicator(close, window=9)
    d["Slow"]  = ta.trend.ema_indicator(close, window=21)
    d["Trend"] = ta.trend.ema_indicator(close, window=200)
    d["RSI"]   = ta.momentum.rsi(close, window=14)
    d["ATR"]   = ta.volatility.average_true_range(high, low, close, window=14)
    d["ADX"]   = ta.trend.adx(high, low, close, window=14)

    d = d.dropna().copy()
    d["prev_Fast"] = d["Fast"].shift(1)
    d["prev_Slow"] = d["Slow"].shift(1)

    session_ok = ((d.index.hour >= 7) & (d.index.hour <= 18)) if use_session_filter else True
    adx_ok     = (d["ADX"] >= ADX_THRESHOLD) if use_adx else True

    d["Signal"] = "HOLD"
    long_cond = (
        (d["Fast"] > d["Slow"]) &
        (d["prev_Fast"] <= d["prev_Slow"]) &
        (d["Close"] > d["Trend"]) &
        (d["RSI"] < 68) &
        session_ok &
        adx_ok
    )
    short_cond = (
        (d["Fast"] < d["Slow"]) &
        (d["prev_Fast"] >= d["prev_Slow"]) &
        (d["Close"] < d["Trend"]) &
        (d["RSI"] > 32) &
        session_ok &
        adx_ok
    )
    d.loc[long_cond, "Signal"]  = "BUY_LONG"
    d.loc[short_cond, "Signal"] = "SELL_SHORT"
    return d


def run_backtest(df, label, bars_per_year):
    """Run candle-by-candle simulation with High/Low SL/TP checks and 1.0p spread."""
    capital = STARTING_CAPITAL
    position = None
    entry_price = stop_loss = take_profit = 0.0
    units = 0
    total_costs = 0.0
    trade_pnls = []
    equity_curve = [capital]
    equity_dates = [df.index[0]]

    for dt, row in df.iterrows():
        p, h, l = float(row["Close"]), float(row["High"]), float(row["Low"])
        atr, sig = float(row["ATR"]), row["Signal"]

        if position == "LONG":
            exit_p = stop_loss if l <= stop_loss else (take_profit if h >= take_profit else None)
            if exit_p is not None:
                cost = SPREAD_PIPS * PIP_SIZE * units
                pnl = (exit_p - entry_price) * units - cost
                capital += pnl
                total_costs += cost
                trade_pnls.append(pnl)
                position = None
        elif position == "SHORT":
            exit_p = stop_loss if h >= stop_loss else (take_profit if l <= take_profit else None)
            if exit_p is not None:
                cost = SPREAD_PIPS * PIP_SIZE * units
                pnl = (entry_price - exit_p) * units - cost
                capital += pnl
                total_costs += cost
                trade_pnls.append(pnl)
                position = None

        if position is None and sig in ("BUY_LONG", "SELL_SHORT"):
            risk_dlr = capital * RISK_PER_TRADE
            sl_dist  = max(atr * SL_ATR, MIN_SL_PIPS)
            tp_dist  = sl_dist * (TP_ATR / SL_ATR)
            units    = max(round(risk_dlr / sl_dist), 1)
            entry_price = p
            if sig == "BUY_LONG":
                stop_loss, take_profit = p - sl_dist, p + tp_dist
                position = "LONG"
            else:
                stop_loss, take_profit = p + sl_dist, p - tp_dist
                position = "SHORT"

        if position == "LONG":
            equity_curve.append(capital + (p - entry_price) * units)
        elif position == "SHORT":
            equity_curve.append(capital + (entry_price - p) * units)
        else:
            equity_curve.append(capital)
        equity_dates.append(dt)

    wins = [x for x in trade_pnls if x > 0]
    losses = [x for x in trade_pnls if x <= 0]
    n_trades = len(trade_pnls)
    win_rate = (len(wins) / n_trades * 100) if n_trades > 0 else 0.0
    pf = (sum(wins) / abs(sum(losses))) if losses and sum(losses) != 0 else 0.0
    ret_pct = ((capital - STARTING_CAPITAL) / STARTING_CAPITAL) * 100

    eq_s = pd.Series(equity_curve)
    dd = (eq_s - eq_s.cummax()) / eq_s.cummax() * 100
    max_dd = abs(dd.min())
    rets = eq_s.pct_change().dropna()
    sharpe = (rets.mean() / rets.std() * np.sqrt(bars_per_year)) if rets.std() > 0 else 0.0

    return {
        "Config": label,
        "Trades": n_trades,
        "Win Rate %": round(win_rate, 1),
        "Spread Cost ($)": round(total_costs, 2),
        "Profit Factor": round(pf, 2),
        "Sharpe": round(sharpe, 2),
        "Max DD %": round(max_dd, 2),
        "Final ($)": round(capital, 2),
        "Net Return %": round(ret_pct, 2),
        "_dates": equity_dates,
        "_equity": equity_curve,
    }


print("📂 Loading 1-Hour EUR/USD dataset and resampling 4-Hour candles...")
df_1h = load_hourly_data(CSV_FILE)
df_4h = resample_to_4h(df_1h)
print(f"   • 1H bars: {len(df_1h):,} | 4H bars: {len(df_4h):,}")

configs = [
    ("1H Baseline",       prepare_signals(df_1h, use_adx=False, use_session_filter=True),  252 * 24),
    ("1H + ADX >= 22",    prepare_signals(df_1h, use_adx=True,  use_session_filter=True),  252 * 24),
    ("4H Baseline",       prepare_signals(df_4h, use_adx=False, use_session_filter=False), 252 * 6),
    ("4H + ADX >= 22",    prepare_signals(df_4h, use_adx=True,  use_session_filter=False), 252 * 6),
]

# Find common cutoff for the recent 40% out-of-sample window
oos_cutoff = df_1h.index[int(len(df_1h) * 0.6)]

full_results = [run_backtest(sig_df, name, bpy) for name, sig_df, bpy in configs]
oos_results  = [run_backtest(sig_df[sig_df.index >= oos_cutoff], name, bpy) for name, sig_df, bpy in configs]

cols = ["Config", "Trades", "Win Rate %", "Spread Cost ($)", "Profit Factor", "Sharpe", "Max DD %", "Final ($)", "Net Return %"]
full_table = pd.DataFrame([{k: r[k] for k in cols} for r in full_results])
oos_table  = pd.DataFrame([{k: r[k] for k in cols} for r in oos_results])

print("\n" + "=" * 92)
print("   📊 FULL ~2-YEAR COMPARISON (EUR/USD, 1.0 pip realistic spread)")
print("=" * 92)
print(full_table.to_string(index=False))

print("\n" + "=" * 92)
print(f"   🔬 RECENT 40% OUT-OF-SAMPLE WINDOW (From {oos_cutoff.strftime('%Y-%m-%d')} onward)")
print("=" * 92)
print(oos_table.to_string(index=False))
print("=" * 92)

# Save summary CSV
full_table["Window"] = "Full 2Y"
oos_table["Window"]  = "Recent 40% OOS"
pd.concat([full_table, oos_table], ignore_index=True).to_csv("results/adx_4h_summary.csv", index=False)

# Plot equity comparison
fig, ax = plt.subplots(figsize=(14, 6))
palette = ["#64748b", "#2563eb", "#f59e0b", "#10b981"]
for res, color in zip(full_results, palette):
    ax.plot(res["_dates"], res["_equity"], label=f"{res['Config']} ({res['Net Return %']:+.2f}%, {res['Trades']} trades)",
            linewidth=1.8, color=color)

ax.axhline(STARTING_CAPITAL, color="black", linestyle="--", linewidth=0.9, alpha=0.6)
ax.axvline(oos_cutoff, color="#dc2626", linestyle=":", linewidth=1.2, label="Recent 40% Window Start")
ax.set_title("EUR/USD Strategy Upgrade: 1H vs 4H Candles & ADX Trend Filter (1.0 pip Spread)", fontsize=13, fontweight="bold")
ax.set_ylabel("Portfolio Value (USD)")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.grid(alpha=0.3)
ax.legend(loc="upper left")
plt.tight_layout()

chart_path = "results/adx_4h_comparison.png"
plt.savefig(chart_path, dpi=150)
plt.close()

print(f"\n💾 Summary saved to: results/adx_4h_summary.csv")
print(f"📈 Comparison chart saved to: {chart_path}")
