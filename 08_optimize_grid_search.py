# ============================================================
#  SCRIPT 8: Strategy Parameter Optimization & Robustness Grid
#  forex_bot / 08_optimize_grid_search.py
#
#  WHAT THIS SCRIPT TEACHES:
#    How do professional quants find optimal indicator settings?
#    They don't guess — they run a Grid Search across historical data.
#
#    ⚠️ THE DANGER: OVERFITTING (Curve-Fitting)
#    If you pick an isolated "super lucky" parameter, it will fail
#    in live trading. You want a "Parameter Plateau" — where
#    neighboring settings all perform profitably.
#
#  PARAMETERS SCANNED:
#    • Fast EMA : [5, 9, 13, 20]
#    • Slow EMA : [21, 34, 50]
#    • SL Multiplier : [1.0, 1.5, 2.0] × ATR
#    • TP Multiplier : [2.0, 3.0, 4.0] × ATR (targeting 1:2 to 1:3 R:R)
# ============================================================

import os
import itertools
import pandas as pd
import ta

CSV_FILE = "data/EURUSD_3y_daily.csv"

print("📂 Loading historical EUR/USD data for optimization...")
try:
    raw = pd.read_csv(CSV_FILE, index_col=0, parse_dates=True, header=[0, 1])
    raw.columns = raw.columns.get_level_values(0)
except Exception:
    raw = pd.read_csv(CSV_FILE, index_col=0, parse_dates=True)

raw = raw.loc[:, ~raw.columns.duplicated()]
close = raw["Close"].astype(float)
high  = raw["High"].astype(float)
low   = raw["Low"].astype(float)

# Precalculate indicators that don't change
raw["EMA_200"] = ta.trend.ema_indicator(close, window=200)
raw["RSI"]     = ta.momentum.rsi(close, window=14)
raw["ATR"]     = ta.volatility.average_true_range(high, low, close, window=14)

# Grid search parameter space
fast_emas = [5, 9, 13]
slow_emas = [21, 34, 50]
sl_multipliers = [1.0, 1.5, 2.0]
tp_multipliers = [2.0, 3.0, 4.0]

param_combinations = []
for f, s, sl, tp in itertools.product(fast_emas, slow_emas, sl_multipliers, tp_multipliers):
    if f < s:  # Fast EMA must be strictly faster than slow EMA
        param_combinations.append((f, s, sl, tp))

print(f"🔬 Testing {len(param_combinations)} distinct parameter combinations...")

STARTING_CAPITAL = 10_000.0
RISK_PER_TRADE   = 0.01

results = []

for fast_w, slow_w, sl_atr, tp_atr in param_combinations:
    df = raw.copy()
    df["Fast"] = ta.trend.ema_indicator(close, window=fast_w)
    df["Slow"] = ta.trend.ema_indicator(close, window=slow_w)
    df.dropna(inplace=True)

    df["prev_Fast"] = df["Fast"].shift(1)
    df["prev_Slow"] = df["Slow"].shift(1)

    df["Signal"] = "HOLD"
    long_cond = (
        (df["Fast"] > df["Slow"]) &
        (df["prev_Fast"] <= df["prev_Slow"]) &
        (df["Close"] > df["EMA_200"]) &
        (df["RSI"] < 70)
    )
    short_cond = (
        (df["Fast"] < df["Slow"]) &
        (df["prev_Fast"] >= df["prev_Slow"]) &
        (df["Close"] < df["EMA_200"]) &
        (df["RSI"] > 30)
    )
    df.loc[long_cond, "Signal"]  = "BUY_LONG"
    df.loc[short_cond, "Signal"] = "SELL_SHORT"

    # Fast vector simulation
    capital = STARTING_CAPITAL
    position = None
    entry_p = 0.0
    sl = 0.0
    tp = 0.0
    units = 0
    trade_pnls = []

    for date, row in df.iterrows():
        p = float(row["Close"])
        atr = float(row["ATR"])
        sig = row["Signal"]

        if position == "LONG":
            if p <= sl:
                pnl = (sl - entry_p) * units
                capital += pnl
                trade_pnls.append(pnl)
                position = None
            elif p >= tp:
                pnl = (tp - entry_p) * units
                capital += pnl
                trade_pnls.append(pnl)
                position = None

        elif position == "SHORT":
            if p >= sl:
                pnl = (entry_p - sl) * units
                capital += pnl
                trade_pnls.append(pnl)
                position = None
            elif p <= tp:
                pnl = (entry_p - tp) * units
                capital += pnl
                trade_pnls.append(pnl)
                position = None

        if position is None:
            risk_dlr = capital * RISK_PER_TRADE
            sl_dist  = atr * sl_atr
            tp_dist  = atr * tp_atr
            units    = max(round(risk_dlr / sl_dist), 1)

            if sig == "BUY_LONG":
                entry_p  = p
                sl       = p - sl_dist
                tp       = p + tp_dist
                position = "LONG"
            elif sig == "SELL_SHORT":
                entry_p  = p
                sl       = p + sl_dist
                tp       = p - tp_dist
                position = "SHORT"

    # Close any open trade at end
    if position is not None:
        last_p = float(df["Close"].iloc[-1])
        pnl = (last_p - entry_p) * units if position == "LONG" else (entry_p - last_p) * units
        capital += pnl
        trade_pnls.append(pnl)

    # Compute stats
    n_trades = len(trade_pnls)
    wins = [x for x in trade_pnls if x > 0]
    losses = [x for x in trade_pnls if x <= 0]
    win_rate = (len(wins) / n_trades * 100) if n_trades > 0 else 0.0
    gross_win = sum(wins)
    gross_loss = abs(sum(losses))
    profit_factor = (gross_win / gross_loss) if gross_loss > 0 else (99.0 if gross_win > 0 else 0.0)
    net_pnl = capital - STARTING_CAPITAL
    ret_pct = (net_pnl / STARTING_CAPITAL) * 100

    results.append({
        "Fast EMA": fast_w,
        "Slow EMA": slow_w,
        "SL_ATR": sl_atr,
        "TP_ATR": tp_atr,
        "Target R:R": f"1:{tp_atr/sl_atr:.1f}",
        "Trades": n_trades,
        "Win Rate %": round(win_rate, 1),
        "Profit Factor": round(profit_factor, 2),
        "Net Return %": round(ret_pct, 2)
    })

res_df = pd.DataFrame(results)
res_df.sort_values(by=["Net Return %", "Profit Factor"], ascending=False, inplace=True)

print("\n" + "=" * 78)
print("             🏆 TOP 10 OPTIMAL PARAMETER COMBINATIONS (EUR/USD)")
print("=" * 78)
print(res_df.head(10).to_string(index=False))
print("=" * 78)

# Check for parameter robustness
profitable_count = len(res_df[res_df["Net Return %"] > 0])
pct_profitable = (profitable_count / len(res_df)) * 100
print(f"\n🧠 ROBUSTNESS AUDIT:")
print(f"   Total parameter sets tested : {len(res_df)}")
print(f"   Profitable parameter sets   : {profitable_count} ({pct_profitable:.1f}%)")
if pct_profitable > 50:
    print("   ✅ High Edge Stability: The core strategy has positive expectancy across a wide range of settings.")
else:
    print("   ⚠️ Fragile Edge: Results depend heavily on specific parameter tuning.")

res_df.to_csv("results/optimization_grid_results.csv", index=False)
print("\n💾 Full grid search results saved to: results/optimization_grid_results.csv")
