# ============================================================
#  SCRIPT 10: Intraday 1-Hour Timeframe Backtester
#  forex_bot / 10_intraday_1h_backtest.py
#
#  WHY 1-HOUR INTRADAY TRADING:
#    Daily charts only produce a few signals per year.
#    1-Hour candles offer:
#      • Active trades every week (Day / Swing trading).
#      • Session-based execution (London & NY market hours).
#      • Over 17,000 candles of deep statistical validation.
#
#  FEATURES:
#    • Dynamic ATR-based Stop-Loss & Take-Profit.
#    • 200 EMA Intraday Macro Trend Filter.
#    • Institutional Session Timing Filter (London 07:00 - NY 18:00 UTC).
# ============================================================

import os
import pandas as pd
import yfinance as yf
import ta
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

CSV_FILE = "data/EURUSD_1h.csv"
os.makedirs("data", exist_ok=True)
os.makedirs("results", exist_ok=True)

# ----------------------------------------------------------
# STEP 1: Download / Load 1-Hour Intraday Data
# ----------------------------------------------------------
if not os.path.exists(CSV_FILE):
    print("📡 Downloading 730 days of 1-Hour EUR/USD candles (~17,000 bars)...")
    raw = yf.download("EURUSD=X", period="730d", interval="1h")
    raw.dropna(inplace=True)
    raw.to_csv(CSV_FILE)
    print(f"💾 Saved {len(raw)} hourly bars to {CSV_FILE}")

print("📂 Loading 1-Hour EUR/USD dataset...")
try:
    df = pd.read_csv(CSV_FILE, index_col=0, parse_dates=True, header=[0, 1])
    df.columns = df.columns.get_level_values(0)
except Exception:
    df = pd.read_csv(CSV_FILE, index_col=0, parse_dates=True)

df = df.loc[:, ~df.columns.duplicated()]
df.index = pd.to_datetime(df.index, utc=True)
close = df["Close"].astype(float)
high  = df["High"].astype(float)
low   = df["Low"].astype(float)

# ----------------------------------------------------------
# STEP 2: Calculate Intraday Indicators
# ----------------------------------------------------------
print("⚙️ Computing indicators on 17,000+ hourly candles...")
df["Fast"]  = ta.trend.ema_indicator(close, window=9)
df["Slow"]  = ta.trend.ema_indicator(close, window=21)
df["Trend"] = ta.trend.ema_indicator(close, window=200)
df["RSI"]   = ta.momentum.rsi(close, window=14)
df["ATR"]   = ta.volatility.average_true_range(high, low, close, window=14)

df = df.dropna().copy()

df["prev_Fast"] = df["Fast"].shift(1)
df["prev_Slow"] = df["Slow"].shift(1)

# Session filter: trade actively during high-liquidity London/NY sessions (07:00 - 18:00 UTC)
# Avoid trading the illiquid Asian session roll-over
df["Hour"] = df.index.hour
is_active_session = (df["Hour"] >= 7) & (df["Hour"] <= 18)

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
# STEP 3: Intraday Simulation Engine
# ----------------------------------------------------------
STARTING_CAPITAL = 10_000.0
RISK_PER_TRADE   = 0.0075    # 0.75% risk per trade (conservative for intraday frequency)
SL_ATR           = 1.2       # 1.2x ATR stop loss
TP_ATR           = 2.8       # 2.8x ATR take profit (approx 1:2.3 Risk:Reward)
SPREAD_PIPS      = 1.0       # Typical EUR/USD broker spread (1.0 pip = 0.0001)
PIP_SIZE         = 0.0001    # 1 pip for non-JPY Forex pairs

capital      = STARTING_CAPITAL
position     = None
entry_price  = 0.0
stop_loss    = 0.0
take_profit  = 0.0
units        = 0
entry_time   = None
total_costs  = 0.0

trade_log    = []
equity_curve = [capital]
equity_dates = [df.index[0]]

def record_trade_exit(side, entry_t, exit_t, entry_p, exit_p, pos_units, reason):
    """Compute gross P&L, deduct broker spread cost, and return trade record."""
    raw_diff = (exit_p - entry_p) if side == "LONG" else (entry_p - exit_p)
    gross_pnl = raw_diff * pos_units
    spread_cost = SPREAD_PIPS * PIP_SIZE * pos_units
    net_trade_pnl = gross_pnl - spread_cost
    record = {
        "Side": side,
        "Entry Date": entry_t,
        "Exit Date": exit_t,
        "Entry": round(entry_p, 5),
        "Exit": round(exit_p, 5),
        "Reason": reason,
        "Spread Cost ($)": round(spread_cost, 2),
        "P&L ($)": round(net_trade_pnl, 2),
        "Result": "✅ WIN" if net_trade_pnl > 0 else "❌ LOSS",
    }
    return net_trade_pnl, spread_cost, record


print(f"🔄 Simulating 1-Hour intraday strategy across {len(df)} candles (Spread: {SPREAD_PIPS} pip)...")

for dt, row in df.iterrows():
    p = float(row["Close"])
    h = float(row["High"])
    l = float(row["Low"])
    atr = float(row["ATR"])
    sig = row["Signal"]

    # 1. Manage Active Position
    if position == "LONG":
        if l <= stop_loss:
            trade_pnl, cost, rec = record_trade_exit("LONG", entry_time, dt, entry_price, stop_loss, units, "🛑 STOP-LOSS")
            capital += trade_pnl
            total_costs += cost
            trade_log.append(rec)
            position = None
        elif h >= take_profit:
            trade_pnl, cost, rec = record_trade_exit("LONG", entry_time, dt, entry_price, take_profit, units, "🎯 TAKE-PROFIT")
            capital += trade_pnl
            total_costs += cost
            trade_log.append(rec)
            position = None

    elif position == "SHORT":
        if h >= stop_loss:
            trade_pnl, cost, rec = record_trade_exit("SHORT", entry_time, dt, entry_price, stop_loss, units, "🛑 STOP-LOSS")
            capital += trade_pnl
            total_costs += cost
            trade_log.append(rec)
            position = None
        elif l <= take_profit:
            trade_pnl, cost, rec = record_trade_exit("SHORT", entry_time, dt, entry_price, take_profit, units, "🎯 TAKE-PROFIT")
            capital += trade_pnl
            total_costs += cost
            trade_log.append(rec)
            position = None

    # 2. Check for New Entry if Flat
    if position is None:
        risk_dlr = capital * RISK_PER_TRADE
        sl_dist  = max(atr * SL_ATR, 0.0008)  # minimum 8 pips
        tp_dist  = sl_dist * (TP_ATR / SL_ATR)
        units    = max(round(risk_dlr / sl_dist), 1)

        if sig == "BUY_LONG":
            entry_price = p
            stop_loss   = p - sl_dist
            take_profit = p + tp_dist
            entry_time  = dt
            position    = "LONG"
        elif sig == "SELL_SHORT":
            entry_price = p
            stop_loss   = p + sl_dist
            take_profit = p - tp_dist
            entry_time  = dt
            position    = "SHORT"

    # Track Equity
    if position == "LONG":
        unrealized = (p - entry_price) * units
        equity_curve.append(capital + unrealized)
    elif position == "SHORT":
        unrealized = (entry_price - p) * units
        equity_curve.append(capital + unrealized)
    else:
        equity_curve.append(capital)
    equity_dates.append(dt)

# ----------------------------------------------------------
# STEP 4: Metrics & Performance
# ----------------------------------------------------------
trade_df = pd.DataFrame(trade_log)
total_trades = len(trade_df)
wins   = trade_df[trade_df["Result"] == "✅ WIN"]
losses = trade_df[trade_df["Result"] == "❌ LOSS"]

win_rate = (len(wins) / total_trades * 100) if total_trades > 0 else 0
net_pnl  = capital - STARTING_CAPITAL
ret_pct  = (net_pnl / STARTING_CAPITAL) * 100

gross_win  = wins["P&L ($)"].sum() if len(wins) > 0 else 0
gross_loss = abs(losses["P&L ($)"].sum()) if len(losses) > 0 else 0
profit_factor = (gross_win / gross_loss) if gross_loss > 0 else 0.0

eq_series = pd.Series(equity_curve)
rolling_max = eq_series.cummax()
drawdowns = (eq_series - rolling_max) / rolling_max * 100
max_drawdown = abs(drawdowns.min())

# Calculate Sharpe Ratio (annualized on hourly data)
returns_pct = eq_series.pct_change().dropna()
sharpe_ratio = (returns_pct.mean() / returns_pct.std() * np.sqrt(252 * 24)) if returns_pct.std() > 0 else 0.0

print("\n" + "=" * 65)
print(f"     ⚡ 1-HOUR INTRADAY FOREX BACKTEST (EUR/USD, {SPREAD_PIPS} pip spread)")
print("=" * 65)
print(f"  Total Candle History       : {len(df):,} hourly bars (~2 years)")
print(f"  Starting Balance           : ${STARTING_CAPITAL:,.2f}")
print(f"  Gross Profit (Pre-Spread)  : ${net_pnl + total_costs:+,.2f}")
print(f"  Total Spread Costs         : -${total_costs:,.2f}")
print(f"  Final Balance (Net)        : ${capital:,.2f}")
print(f"  Net Total Profit           : ${net_pnl:+,.2f} ({ret_pct:+.2f}%)")
print(f"  Total Trades Completed     : {total_trades:,}")
print(f"  Win / Loss Count           : {len(wins)} Wins | {len(losses)} Losses")
print(f"  Win Rate                   : {win_rate:.1f}%")
print(f"  Profit Factor              : {profit_factor:.2f}")
print(f"  Sharpe Ratio               : {sharpe_ratio:.2f}")
print(f"  Max Account Drawdown       : {max_drawdown:.2f}%")
print("=" * 65)

# Save chart & trade log
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), gridspec_kw={'height_ratios': [2.5, 1]})

ax1.plot(equity_dates, equity_curve, color="#2563eb", linewidth=1.5, label="1-Hour Intraday Equity ($)")
ax1.axhline(STARTING_CAPITAL, color="gray", linestyle="--", alpha=0.7)
ax1.fill_between(equity_dates, STARTING_CAPITAL, equity_curve,
                 where=[e >= STARTING_CAPITAL for e in equity_curve], alpha=0.15, color="green")
ax1.fill_between(equity_dates, STARTING_CAPITAL, equity_curve,
                 where=[e < STARTING_CAPITAL for e in equity_curve], alpha=0.15, color="red")
ax1.set_title(f"EUR/USD 1-Hour Bot ({SPREAD_PIPS}p Spread): Net Return {ret_pct:+.2f}% | Trades: {total_trades} | PF: {profit_factor:.2f} | Sharpe: {sharpe_ratio:.2f}",
              fontsize=12, fontweight='bold')
ax1.set_ylabel("Account Balance ($)")
ax1.grid(alpha=0.3)
ax1.legend(loc="upper left")

ax2.plot(equity_dates, drawdowns, color="#dc2626", linewidth=1.2, label="Drawdown (%)")
ax2.fill_between(equity_dates, 0, drawdowns, color="#dc2626", alpha=0.2)
ax2.set_ylabel("Drawdown %")
ax2.set_xlabel("Date")
ax2.grid(alpha=0.3)
ax2.legend(loc="lower left")

for ax in (ax1, ax2):
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

plt.tight_layout()
chart_file = "results/intraday_1h_results.png"
plt.savefig(chart_file, dpi=150)
plt.close()

trade_df.to_csv("results/intraday_1h_trade_log.csv", index=False)
print(f"\n💾 Trade log saved to: results/intraday_1h_trade_log.csv")
print(f"📈 Chart saved to: {chart_file}")
