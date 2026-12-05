# ============================================================
#  SCRIPT 5: Backtest WITH Stop-Loss + Take-Profit
#  forex_bot / 05_sl_tp_backtest.py
#
#  WHY THIS MATTERS (plain English):
#    In Script 4, our bot had no exit rules — it just waited
#    for the NEXT signal. That meant it got cut off with tiny
#    wins and big losses.
#
#    This script adds two critical rules to every trade:
#
#    🛑 STOP-LOSS  = "If the price moves X% against me, EXIT"
#                   This caps your maximum loss per trade.
#
#    🎯 TAKE-PROFIT = "If the price moves Y% in my favour, EXIT"
#                    This locks in profits before they reverse.
#
#    The goal: wins must be BIGGER than losses.
#    Rule of thumb: Risk:Reward of 1:2 (lose $50 → win $100)
#
#  Run it:
#    python 05_sl_tp_backtest.py
# ============================================================

import pandas as pd
import ta
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# ----------------------------------------------------------
# STEP 1: Load EUR/USD data
# ----------------------------------------------------------
print("📂 Loading EUR/USD data...")
data = pd.read_csv("data/EURUSD_daily.csv", index_col=0, parse_dates=True, header=[0, 1])
data.columns = data.columns.get_level_values(0)
data = data.loc[:, ~data.columns.duplicated()]
close = data["Close"].astype(float)

# Recalculate indicators
data["EMA_9"]  = ta.trend.ema_indicator(close, window=9)
data["EMA_21"] = ta.trend.ema_indicator(close, window=21)
data["RSI"]    = ta.momentum.rsi(close, window=14)
data["ATR"]    = ta.volatility.average_true_range(
                     data["High"].astype(float),
                     data["Low"].astype(float),
                     close, window=14)
data.dropna(inplace=True)
print("✅ Data & indicators ready (including ATR for dynamic stop sizing)")

# ----------------------------------------------------------
# STEP 2: Strategy settings — tune these to experiment!
# ----------------------------------------------------------
STARTING_CAPITAL = 10_000   # USD
RISK_PER_TRADE   = 0.01     # Risk 1% of capital per trade (conservative)
LOT_SIZE         = 10_000   # 1 mini lot

# Stop-Loss & Take-Profit — expressed as ATR multiples
#   ATR = Average True Range = how much EUR/USD moves per day on average
#   Using ATR makes the SL/TP adapt to current market volatility
#
#   SL_ATR = 1.5 → Stop-Loss is placed 1.5× the daily ATR below entry
#   TP_ATR = 3.0 → Take-Profit is placed 3.0× the daily ATR above entry
#   → That gives us a 1:2 Risk:Reward ratio
SL_ATR = 1.5   # stop-loss distance  = 1.5 × ATR
TP_ATR = 3.0   # take-profit distance = 3.0 × ATR  → R:R = 1:2

print(f"\n⚙️  Settings:")
print(f"   Risk per trade : {RISK_PER_TRADE*100:.0f}% of capital")
print(f"   SL distance    : {SL_ATR}× ATR")
print(f"   TP distance    : {TP_ATR}× ATR")
print(f"   Risk:Reward    : 1:{TP_ATR/SL_ATR:.1f}  ← this is your edge multiplier")

# ----------------------------------------------------------
# STEP 3: Signal generation (same as before)
# ----------------------------------------------------------
data["prev_EMA_9"]  = data["EMA_9"].shift(1)
data["prev_EMA_21"] = data["EMA_21"].shift(1)

data["Signal"] = "HOLD"
# BUY: EMA9 crosses above EMA21 and RSI is not overbought
buy_cond  = (data["EMA_9"] > data["EMA_21"]) & \
            (data["prev_EMA_9"] <= data["prev_EMA_21"]) & \
            (data["RSI"] < 70)
# SELL: EMA9 crosses below EMA21 and RSI is not oversold
sell_cond = (data["EMA_9"] < data["EMA_21"]) & \
            (data["prev_EMA_9"] >= data["prev_EMA_21"]) & \
            (data["RSI"] > 30)

data.loc[buy_cond,  "Signal"] = "BUY"
data.loc[sell_cond, "Signal"] = "SELL"

# ----------------------------------------------------------
# STEP 4: Run the backtest with SL/TP
# ----------------------------------------------------------
print("\n🔄 Running backtest with Stop-Loss & Take-Profit...")

capital      = STARTING_CAPITAL
position     = None     # None = flat (no open trade)
entry_price  = 0.0
stop_loss    = 0.0
take_profit  = 0.0
units        = 0        # how many units we're holding

trade_log    = []
equity_curve = [capital]
equity_dates = [data.index[0]]

for date, row in data.iterrows():
    price = float(row["Close"])
    atr   = float(row["ATR"])

    # --- Check if an open trade has hit SL or TP ---
    if position == "LONG":
        if price <= stop_loss:
            # 🛑 Stop-Loss hit — exit with controlled loss
            pnl = (price - entry_price) * units
            capital += pnl
            trade_log.append({
                "Entry Date"  : entry_date,
                "Exit Date"   : date,
                "Entry Price" : round(entry_price, 5),
                "Exit Price"  : round(price, 5),
                "Exit Reason" : "🛑 STOP-LOSS",
                "P&L ($)"     : round(pnl, 2),
                "Result"      : "❌ LOSS"
            })
            position = None

        elif price >= take_profit:
            # 🎯 Take-Profit hit — lock in gains
            pnl = (price - entry_price) * units
            capital += pnl
            trade_log.append({
                "Entry Date"  : entry_date,
                "Exit Date"   : date,
                "Entry Price" : round(entry_price, 5),
                "Exit Price"  : round(price, 5),
                "Exit Reason" : "🎯 TAKE-PROFIT",
                "P&L ($)"     : round(pnl, 2),
                "Result"      : "✅ WIN"
            })
            position = None

    # --- Open a new trade on a BUY signal ---
    if row["Signal"] == "BUY" and position is None:
        # Calculate SL and TP using ATR
        sl_distance = atr * SL_ATR   # e.g. 1.5 × 0.005 = 0.0075 (75 pips)
        tp_distance = atr * TP_ATR   # e.g. 3.0 × 0.005 = 0.0150 (150 pips)

        # Position sizing: how many units can we afford given our risk?
        # Risk amount = 1% of capital
        # Units = Risk amount / SL distance (in price)
        risk_amount = capital * RISK_PER_TRADE
        units       = round(risk_amount / sl_distance)
        units       = max(units, 1)   # always trade at least 1 unit

        entry_price = price
        stop_loss   = price - sl_distance
        take_profit = price + tp_distance
        entry_date  = date
        position    = "LONG"

    # --- Signal to SELL while flat — skip (we only go LONG for now) ---
    # (we'll add shorting in a later script)

    # Track equity
    if position == "LONG":
        # Unrealised mark-to-market equity
        unrealised = (price - entry_price) * units
        equity_curve.append(capital + unrealised)
    else:
        equity_curve.append(capital)
    equity_dates.append(date)

# Close any trade still open at end of data
if position == "LONG":
    pnl = (float(data["Close"].iloc[-1]) - entry_price) * units
    capital += pnl
    trade_log.append({
        "Entry Date"  : entry_date,
        "Exit Date"   : data.index[-1],
        "Entry Price" : round(entry_price, 5),
        "Exit Price"  : round(float(data["Close"].iloc[-1]), 5),
        "Exit Reason" : "📅 END OF DATA",
        "P&L ($)"     : round(pnl, 2),
        "Result"      : "✅ WIN" if pnl > 0 else "❌ LOSS"
    })

# ----------------------------------------------------------
# STEP 5: Show results
# ----------------------------------------------------------
trade_df  = pd.DataFrame(trade_log)
total_ret = ((capital - STARTING_CAPITAL) / STARTING_CAPITAL) * 100
n_trades  = len(trade_df)
n_wins    = len(trade_df[trade_df["Result"].str.contains("WIN")]) if n_trades > 0 else 0
n_losses  = n_trades - n_wins
win_rate  = (n_wins / n_trades * 100) if n_trades > 0 else 0
avg_win   = trade_df[trade_df["Result"].str.contains("WIN")]["P&L ($)"].mean() if n_wins > 0 else 0
avg_loss  = trade_df[trade_df["Result"].str.contains("LOSS")]["P&L ($)"].mean() if n_losses > 0 else 0
rr_actual = abs(avg_win / avg_loss) if avg_loss != 0 else 0

print("\n" + "=" * 54)
print("       📊  BACKTEST RESULTS — EUR/USD + SL/TP")
print("=" * 54)
print(f"  Starting Capital   : ${STARTING_CAPITAL:,.2f}")
print(f"  Final Capital      : ${capital:,.2f}")
print(f"  Total Return       : {total_ret:+.2f}%")
print(f"  Total Trades       : {n_trades}")
print(f"  Wins               : {n_wins}  |  Losses: {n_losses}")
print(f"  Win Rate           : {win_rate:.1f}%")
print(f"  Avg Win            : ${avg_win:,.2f}")
print(f"  Avg Loss           : ${avg_loss:,.2f}")
print(f"  Actual R:R         : 1:{rr_actual:.2f}  (target was 1:{TP_ATR/SL_ATR:.1f})")
print("=" * 54)

if n_trades > 0:
    print("\n📋 Trade Log:\n")
    print(trade_df.to_string(index=False))
else:
    print("\n⚠️  No completed trades — try loosening signal conditions")

# ----------------------------------------------------------
# STEP 6: Draw equity curve chart
# ----------------------------------------------------------
print("\n📈 Drawing equity curve...")

fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(equity_dates, equity_curve, color="steelblue", linewidth=2, label="Portfolio Value")
ax.axhline(STARTING_CAPITAL, color="gray", linestyle="--", linewidth=1, label="Starting Capital")
ax.fill_between(equity_dates, STARTING_CAPITAL, equity_curve,
                where=[e >= STARTING_CAPITAL for e in equity_curve],
                alpha=0.15, color="green", label="Profit zone")
ax.fill_between(equity_dates, STARTING_CAPITAL, equity_curve,
                where=[e < STARTING_CAPITAL for e in equity_curve],
                alpha=0.15, color="red", label="Loss zone")

ax.set_title(f"EUR/USD — EMA Crossover + SL/TP Backtest\n"
             f"Return: {total_ret:+.2f}%  |  Trades: {n_trades}  |  "
             f"Win Rate: {win_rate:.0f}%  |  R:R 1:{rr_actual:.1f}", fontsize=12)
ax.set_ylabel("Portfolio Value (USD)")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
plt.xticks(rotation=30)
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()

chart_path = "results/backtest_sl_tp.png"
plt.savefig(chart_path, dpi=150)
plt.close()

# Save trade log
if n_trades > 0:
    trade_df.to_csv("results/trade_log_sl_tp.csv", index=False)
    print(f"💾 Trade log saved to: results/trade_log_sl_tp.csv")

print(f"💾 Chart saved to: {chart_path}")
print("\n🎉 Script 5 complete!")
print("\n💡 KEY INSIGHT — Compare Script 4 vs Script 5:")
print("   Script 4 (no SL/TP): win $3.51, lose $7.71 → bad R:R")
print(f"   Script 5 (with SL/TP): avg win ${avg_win:,.2f}, avg loss ${avg_loss:,.2f}")
print("\n   👉 Experiment: change SL_ATR and TP_ATR at the top of this")
print("      file and re-run to see how R:R affects profitability!")
