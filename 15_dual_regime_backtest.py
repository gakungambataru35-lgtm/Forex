# ============================================================
#  SCRIPT 15: Dual-Regime Strategy (Trend + Mean-Reversion)
#  forex_bot / 15_dual_regime_backtest.py
#
#  WHY DUAL-REGIME (INSTITUTIONAL PORTFOLIO DESIGN):
#    Trend-following bots (EMA crossovers) make money in big
#    trends (ADX >= 22) but sit idle or bleed in choppy ranges.
#    Mean-reversion bots thrive in sideways markets (ADX < 20)
#    by fading extreme moves back toward the mean.
#
#  THE TWO ENGINES (4-Hour Candles, 1.0 pip spread):
#    1. TREND ENGINE (ADX >= 22):
#       • EMA 9/21 crossover aligned with 200 EMA
#       • SL = 1.2× ATR | TP = 2.8× ATR (1:2.33 R:R)
#
#    2. MEAN-REVERSION ENGINE (ADX < 20):
#       • BUY  when Close <= Lower Bollinger Band (20, 2.0) & RSI < 32
#       • SELL when Close >= Upper Bollinger Band (20, 2.0) & RSI > 68
#       • SL = 1.5× ATR | TP = Middle Bollinger Band (or min 1.5× ATR)
# ============================================================

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from strategy import resample_to_4h, add_dual_regime_signals, calculate_sl_tp_distances

CSV_FILE = "data/EURUSD_1h.csv"
os.makedirs("results", exist_ok=True)

STARTING_CAPITAL = 10_000.0
RISK_PER_TRADE   = 0.0075
MIN_SL_PIPS      = 0.0008   # 8 pips minimum stop
SPREAD_PIPS      = 1.0
PIP_SIZE         = 0.0001


def load_4h_data(path):
    """Load 1-hour CSV and resample into clean 4-Hour OHLC candles."""
    try:
        raw = pd.read_csv(path, index_col=0, parse_dates=True, header=[0, 1])
        raw.columns = raw.columns.get_level_values(0)
    except Exception:
        raw = pd.read_csv(path, index_col=0, parse_dates=True)

    raw = raw.loc[:, ~raw.columns.duplicated()].copy()
    raw.index = pd.to_datetime(raw.index, utc=True)
    for col in ["Open", "High", "Low", "Close"]:
        raw[col] = raw[col].astype(float)

    return resample_to_4h(raw)


def run_backtest(df, mode, label):
    """
    Simulate 4H candles with realistic 1.0p spread.
    mode: 'trend', 'mean_reversion', or 'dual'
    """
    capital = STARTING_CAPITAL
    position = None
    entry_price = stop_loss = take_profit = 0.0
    units = 0
    total_costs = 0.0
    trade_log = []
    equity_curve = [capital]
    equity_dates = [df.index[0]]

    for dt, row in df.iterrows():
        p, h, l = float(row["Close"]), float(row["High"]), float(row["Low"])
        atr = float(row["ATR"])

        if position is not None:
            side = position["side"]
            exit_p = None
            reason = None
            if side == "LONG":
                if l <= stop_loss:
                    exit_p, reason = stop_loss, "🛑 STOP-LOSS"
                elif h >= take_profit:
                    exit_p, reason = take_profit, "🎯 TAKE-PROFIT"
            else:
                if h >= stop_loss:
                    exit_p, reason = stop_loss, "🛑 STOP-LOSS"
                elif l <= take_profit:
                    exit_p, reason = take_profit, "🎯 TAKE-PROFIT"

            if exit_p is not None:
                cost = SPREAD_PIPS * PIP_SIZE * units
                raw_diff = (exit_p - entry_price) if side == "LONG" else (entry_price - exit_p)
                pnl = raw_diff * units - cost
                capital += pnl
                total_costs += cost
                trade_log.append({
                    "Engine": position["engine"], "Side": side,
                    "Entry Date": position["date"], "Exit Date": dt,
                    "P&L ($)": round(pnl, 2), "Reason": reason,
                    "Result": "✅ WIN" if pnl > 0 else "❌ LOSS"
                })
                position = None

        if position is None:
            chosen_engine = None
            sig = "HOLD"
            if mode in ("trend", "dual") and row["Trend_Sig"] != "HOLD":
                chosen_engine = "TREND"
                sig = row["Trend_Sig"]
            elif mode in ("mean_reversion", "dual") and row["MR_Sig"] != "HOLD":
                chosen_engine = "MEAN_REV"
                sig = row["MR_Sig"]

            if sig != "HOLD":
                risk_dlr = capital * RISK_PER_TRADE
                sl_dist, tp_dist = calculate_sl_tp_distances(
                    chosen_engine, atr, row["BB_Mid"], p, MIN_SL_PIPS
                )

                units = max(round(risk_dlr / sl_dist), 1)
                entry_price = p
                side = "LONG" if sig == "BUY_LONG" else "SHORT"
                stop_loss   = (p - sl_dist) if side == "LONG" else (p + sl_dist)
                take_profit = (p + tp_dist) if side == "LONG" else (p - tp_dist)
                position = {"side": side, "engine": chosen_engine, "date": dt}

        if position is not None:
            unrealized = ((p - entry_price) if position["side"] == "LONG" else (entry_price - p)) * units
            equity_curve.append(capital + unrealized)
        else:
            equity_curve.append(capital)
        equity_dates.append(dt)

    tdf = pd.DataFrame(trade_log)
    n_trades = len(tdf)
    wins = tdf[tdf["P&L ($)"] > 0] if n_trades > 0 else pd.DataFrame()
    losses = tdf[tdf["P&L ($)"] <= 0] if n_trades > 0 else pd.DataFrame()
    win_rate = (len(wins) / n_trades * 100) if n_trades > 0 else 0.0
    pf = (wins["P&L ($)"].sum() / abs(losses["P&L ($)"].sum())) if len(losses) > 0 and losses["P&L ($)"].sum() != 0 else 0.0
    ret_pct = ((capital - STARTING_CAPITAL) / STARTING_CAPITAL) * 100

    eq_s = pd.Series(equity_curve)
    dd = (eq_s - eq_s.cummax()) / eq_s.cummax() * 100
    max_dd = abs(dd.min())
    rets = eq_s.pct_change().dropna()
    sharpe = (rets.mean() / rets.std() * np.sqrt(252 * 6)) if rets.std() > 0 else 0.0

    return {
        "Strategy": label,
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
        "_trades": tdf,
    }


print("📂 Loading 4-Hour EUR/USD dataset...")
df_4h = add_dual_regime_signals(load_4h_data(CSV_FILE))
oos_cutoff = df_4h.index[int(len(df_4h) * 0.6)]

modes = [
    ("trend",          "Trend Only (ADX >= 22)"),
    ("mean_reversion", "Mean-Rev Only (ADX < 20)"),
    ("dual",           "Dual-Regime (Trend + MR)"),
]

full_res = [run_backtest(df_4h, m, lbl) for m, lbl in modes]
oos_res  = [run_backtest(df_4h[df_4h.index >= oos_cutoff], m, lbl) for m, lbl in modes]

cols = ["Strategy", "Trades", "Win Rate %", "Spread Cost ($)", "Profit Factor", "Sharpe", "Max DD %", "Final ($)", "Net Return %"]
full_tbl = pd.DataFrame([{k: r[k] for k in cols} for r in full_res])
oos_tbl  = pd.DataFrame([{k: r[k] for k in cols} for r in oos_res])

print("\n" + "=" * 96)
print("   📊 FULL ~2-YEAR 4H COMPARISON: TREND vs MEAN-REVERSION vs DUAL-REGIME (1.0p spread)")
print("=" * 96)
print(full_tbl.to_string(index=False))

print("\n" + "=" * 96)
print(f"   🔬 RECENT 40% CHOPPY WINDOW (From {oos_cutoff.strftime('%Y-%m-%d')} onward)")
print("=" * 96)
print(oos_tbl.to_string(index=False))
print("=" * 96)

# Engine breakdown for Dual-Regime
dual_trades = full_res[2]["_trades"]
if len(dual_trades) > 0:
    print("\n🔧 Dual-Regime Breakdown by Engine (Full 2Y):")
    for eng, grp in dual_trades.groupby("Engine"):
        wr = (grp["P&L ($)"] > 0).mean() * 100
        print(f"   • {eng:10}: {len(grp):3} trades | Win Rate: {wr:5.1f}% | Net P&L: ${grp['P&L ($)'].sum():+,.2f}")

# Save plot
fig, ax = plt.subplots(figsize=(14, 6))
colors = ["#2563eb", "#f59e0b", "#10b981"]
for res, col in zip(full_res, colors):
    ax.plot(res["_dates"], res["_equity"], label=f"{res['Strategy']} ({res['Net Return %']:+.2f}%, {res['Trades']} trades)",
            linewidth=2.0, color=col)

ax.axhline(STARTING_CAPITAL, color="black", linestyle="--", linewidth=0.9, alpha=0.6)
ax.axvline(oos_cutoff, color="#dc2626", linestyle=":", linewidth=1.2, label="Recent 40% Window Start")
ax.set_title("Dual-Regime 4H Bot: Trend (ADX>=22) + Mean-Reversion (ADX<20) vs Single Engines", fontsize=13, fontweight="bold")
ax.set_ylabel("Portfolio Value (USD)")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.grid(alpha=0.3)
ax.legend(loc="upper left")
plt.tight_layout()

chart_path = "results/dual_regime_4h.png"
plt.savefig(chart_path, dpi=150)
plt.close()

full_tbl["Window"] = "Full 2Y"
oos_tbl["Window"]  = "Recent 40% OOS"
pd.concat([full_tbl, oos_tbl], ignore_index=True).to_csv("results/dual_regime_summary.csv", index=False)
if len(dual_trades) > 0:
    dual_trades.to_csv("results/dual_regime_trade_log.csv", index=False)

print(f"\n💾 Summary saved to: results/dual_regime_summary.csv")
print(f"📈 Chart saved to: {chart_path}")
