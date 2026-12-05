# ============================================================
#  SCRIPT 13: Machine Learning Market Regime Filter (1-Hour Data)
#  forex_bot / 13_ml_regime_filter.py
#
#  HOW QUANT HEDGE FUNDS USE MACHINE LEARNING:
#    Instead of asking an AI to predict tomorrow's exact price,
#    we train a Random Forest Classifier to act as a "Gatekeeper":
#      1. The rule-based strategy generates candidate signals (1H candles).
#      2. The ML model inspects multi-dimensional regime features
#         (Volatility, Trend Slope, Bollinger Bandwidth, RSI, Hour).
#      3. The ML model estimates: "What is the probability this setup wins?"
#      4. Setups below our expectancy threshold are rejected!
# ============================================================

import os
import pandas as pd
import numpy as np
import ta
from sklearn.ensemble import RandomForestClassifier
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CSV_FILE = "data/EURUSD_1h.csv"
os.makedirs("results", exist_ok=True)

# Strategy & risk settings matching Script 10 (1-Hour Intraday)
SL_ATR         = 1.2
TP_ATR         = 2.8
MIN_SL_PIPS    = 0.0008     # 8 pips floor
SPREAD_PIPS    = 1.0        # 1.0 pip realistic spread
PIP_SIZE       = 0.0001
STARTING_CAP   = 10_000.0
RISK_PER_TRADE = 0.0075
# With 1:2.33 R:R, break-even win rate is ~30%. Reject signals below 35% predicted win prob.
MIN_WIN_PROB   = 0.35


def load_hourly_data(path):
    """Load 1-hour OHLC CSV cleanly regardless of single or multi-level headers."""
    try:
        raw = pd.read_csv(path, index_col=0, parse_dates=True, header=[0, 1])
        raw.columns = raw.columns.get_level_values(0)
    except Exception:
        raw = pd.read_csv(path, index_col=0, parse_dates=True)

    raw = raw.loc[:, ~raw.columns.duplicated()].copy()
    raw.index = pd.to_datetime(raw.index, utc=True)
    return raw


def label_trade_outcome(df, start_pos, sig, entry_p, atr, max_bars=96):
    """Look forward using High/Low wicks to determine SL/TP outcome and R-multiple."""
    sl_dist = max(atr * SL_ATR, MIN_SL_PIPS)
    tp_dist = sl_dist * (TP_ATR / SL_ATR)

    if sig == "BUY_LONG":
        sl, tp = entry_p - sl_dist, entry_p + tp_dist
    else:
        sl, tp = entry_p + sl_dist, entry_p - tp_dist

    future = df.iloc[start_pos + 1 : start_pos + 1 + max_bars]
    for f_dt, f_row in future.iterrows():
        h, l = float(f_row["High"]), float(f_row["Low"])
        if sig == "BUY_LONG":
            if l <= sl:
                return 0, -1.0, f_dt
            if h >= tp:
                return 1, TP_ATR / SL_ATR, f_dt
        else:
            if h >= sl:
                return 0, -1.0, f_dt
            if l <= tp:
                return 1, TP_ATR / SL_ATR, f_dt

    # Timeout exit at last available close
    if len(future) > 0:
        last_p = float(future["Close"].iloc[-1])
        r_mult = ((last_p - entry_p) if sig == "BUY_LONG" else (entry_p - last_p)) / sl_dist
        return (1 if r_mult > 0 else 0), r_mult, future.index[-1]
    return 0, 0.0, df.index[start_pos]


def simulate_non_overlapping(signals_df, full_df, approved_col=None):
    """Simulate realistic non-overlapping trades with spread on out-of-sample signals."""
    cap = STARTING_CAP
    busy_until = None
    pnls = []

    for _, row in signals_df.iterrows():
        if approved_col is not None and not row[approved_col]:
            continue
        dt = row["Date"]
        if busy_until is not None and dt <= busy_until:
            continue

        entry_p = float(full_df.loc[dt, "Close"])
        atr = float(full_df.loc[dt, "ATR"])
        sl_dist = max(atr * SL_ATR, MIN_SL_PIPS)
        risk_dlr = cap * RISK_PER_TRADE
        units = max(round(risk_dlr / sl_dist), 1)
        spread_cost = SPREAD_PIPS * PIP_SIZE * units

        trade_pnl = (row["R_Multiple"] * risk_dlr) - spread_cost
        cap += trade_pnl
        pnls.append(trade_pnl)
        busy_until = row["Exit_Date"]

    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    win_rate = (len(wins) / len(pnls) * 100) if pnls else 0.0
    pf = (sum(wins) / abs(sum(losses))) if losses and sum(losses) != 0 else 0.0
    ret_pct = ((cap - STARTING_CAP) / STARTING_CAP) * 100
    return {
        "trades": len(pnls),
        "wins": len(wins),
        "win_rate": win_rate,
        "profit_factor": pf,
        "final_cap": cap,
        "ret_pct": ret_pct,
    }


print("📂 Loading 1-Hour EUR/USD data for Machine Learning model...")
df = load_hourly_data(CSV_FILE)
close = df["Close"].astype(float)
high  = df["High"].astype(float)
low   = df["Low"].astype(float)

# ----------------------------------------------------------
# STEP 1: Feature Engineering for AI Regime Classification
# ----------------------------------------------------------
print("🧠 Engineering multi-dimensional intraday regime features...")
df["Fast"]  = ta.trend.ema_indicator(close, window=9)
df["Slow"]  = ta.trend.ema_indicator(close, window=21)
df["Trend"] = ta.trend.ema_indicator(close, window=200)
df["RSI"]   = ta.momentum.rsi(close, window=14)
df["ATR"]   = ta.volatility.average_true_range(high, low, close, window=14)

bb = ta.volatility.BollingerBands(close, window=20, window_dev=2)
df["feat_volatility"]  = df["ATR"] / close
df["feat_trend_slope"] = (df["Trend"] - df["Trend"].shift(24)) / df["Trend"]  # 24-hour trend slope
df["feat_bb_width"]    = (bb.bollinger_hband() - bb.bollinger_lband()) / close
df["feat_dist_slow"]   = (close - df["Slow"]) / close
df["feat_rsi"]         = df["RSI"] / 100.0
df["feat_hour"]        = df.index.hour / 24.0

df = df.dropna().copy()
df["prev_Fast"] = df["Fast"].shift(1)
df["prev_Slow"] = df["Slow"].shift(1)
is_active_session = (df.index.hour >= 7) & (df.index.hour <= 18)

df["Signal"] = "HOLD"
long_cond = (
    (df["Fast"] > df["Slow"]) &
    (df["prev_Fast"] <= df["prev_Slow"]) &
    (df["Close"] > df["Trend"]) &
    (df["RSI"] < 68) &
    is_active_session
)
short_cond = (
    (df["Fast"] < df["Slow"]) &
    (df["prev_Fast"] >= df["prev_Slow"]) &
    (df["Close"] < df["Trend"]) &
    (df["RSI"] > 32) &
    is_active_session
)
df.loc[long_cond, "Signal"]  = "BUY_LONG"
df.loc[short_cond, "Signal"] = "SELL_SHORT"

# ----------------------------------------------------------
# STEP 2: Label Historical Outcomes
# ----------------------------------------------------------
print("🏷️ Labeling 1-Hour setups with High/Low SL/TP targets...")
labeled_rows = []
signal_positions = np.where(df["Signal"] != "HOLD")[0]

for pos in signal_positions:
    if pos >= len(df) - 10:  # skip trailing bars without enough forward history
        continue
    dt = df.index[pos]
    row = df.iloc[pos]
    win, r_mult, exit_dt = label_trade_outcome(
        df, pos, row["Signal"], float(row["Close"]), float(row["ATR"])
    )
    labeled_rows.append({
        "Date": dt,
        "Exit_Date": exit_dt,
        "Signal": row["Signal"],
        "Win": win,
        "R_Multiple": r_mult,
        "feat_volatility": float(row["feat_volatility"]),
        "feat_trend_slope": float(row["feat_trend_slope"]),
        "feat_bb_width": float(row["feat_bb_width"]),
        "feat_dist_slow": float(row["feat_dist_slow"]),
        "feat_rsi": float(row["feat_rsi"]),
        "feat_hour": float(row["feat_hour"]),
    })

dataset = pd.DataFrame(labeled_rows)
print(f"📊 Total 1-Hour candidate signals identified: {len(dataset)}")

# ----------------------------------------------------------
# STEP 3: Train Random Forest Classifier (Chronological Split)
# ----------------------------------------------------------
FEATURE_COLS = [
    "feat_volatility", "feat_trend_slope", "feat_bb_width",
    "feat_dist_slow", "feat_rsi", "feat_hour"
]
split_idx = int(len(dataset) * 0.6)
train_df = dataset.iloc[:split_idx].copy()
# Leave a small purge gap so no training trade's exit overlaps into test start
test_start_dt = train_df["Exit_Date"].max()
test_df = dataset.iloc[split_idx:]
test_df = test_df[test_df["Date"] > test_start_dt].copy()

rf_model = RandomForestClassifier(
    n_estimators=200, max_depth=4, min_samples_leaf=8, random_state=42
)
rf_model.fit(train_df[FEATURE_COLS], train_df["Win"])

importances = pd.Series(rf_model.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
print("\n🤖 AI Feature Importance (What matters most to the ML gatekeeper?):")
for f, imp in importances.items():
    print(f"   • {f:18}: {imp*100:.1f}%")

test_df["ML_Prob"] = rf_model.predict_proba(test_df[FEATURE_COLS])[:, 1]
test_df["ML_Filter_Approve"] = test_df["ML_Prob"] >= MIN_WIN_PROB

# ----------------------------------------------------------
# STEP 4: Out-of-Sample Comparison (Baseline vs AI-Filtered)
# ----------------------------------------------------------
base_stats = simulate_non_overlapping(test_df, df, approved_col=None)
ml_stats   = simulate_non_overlapping(test_df, df, approved_col="ML_Filter_Approve")

print("\n" + "=" * 72)
print("   🔬 OUT-OF-SAMPLE 1H TEST: BASELINE vs MACHINE LEARNING FILTER")
print(f"   (Train signals: {len(train_df)} | Unseen Test signals: {len(test_df)} | Spread: {SPREAD_PIPS} pip)")
print("=" * 72)
print(f"  Baseline Trades Taken      : {base_stats['trades']}")
print(f"  Baseline Win Rate          : {base_stats['win_rate']:.1f}%")
print(f"  Baseline Profit Factor     : {base_stats['profit_factor']:.2f}")
print(f"  Baseline Net Return        : {base_stats['ret_pct']:+.2f}% (${base_stats['final_cap']:,.2f})")
print("  " + "—" * 68)
print(f"  AI-Approved Trades Taken   : {ml_stats['trades']} (Threshold >= {MIN_WIN_PROB*100:.0f}% win prob)")
print(f"  AI-Filtered Win Rate       : {ml_stats['win_rate']:.1f}% ({ml_stats['win_rate'] - base_stats['win_rate']:+.1f}%)")
print(f"  AI-Filtered Profit Factor  : {ml_stats['profit_factor']:.2f}")
print(f"  AI-Filtered Net Return     : {ml_stats['ret_pct']:+.2f}% (${ml_stats['final_cap']:,.2f})")
print("=" * 72)

# ----------------------------------------------------------
# STEP 5: Visualizing Feature Importance
# ----------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 5))
importances.sort_values().plot(kind="barh", color="#3b82f6", ax=ax)
ax.set_title("Random Forest 1-Hour Regime Feature Importance", fontsize=12, fontweight="bold")
ax.set_xlabel("Relative Predictive Weight")
ax.grid(alpha=0.3)
plt.tight_layout()

chart_file = "results/ml_feature_importance.png"
plt.savefig(chart_file, dpi=150)
plt.close()

test_df.to_csv("results/ml_evaluation_signals.csv", index=False)
print(f"\n💾 ML evaluation data saved to: results/ml_evaluation_signals.csv")
print(f"📈 Feature importance chart saved to: {chart_file}")
print("🎉 Script 13 complete!")
