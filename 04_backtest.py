# ============================================================
#  SCRIPT 4: Backtest Your Strategy
#  forex_bot / 04_backtest.py
#
#  What this does:
#    - Simulates trading EUR/USD with $10,000 starting capital
#    - Uses the BUY/SELL signals from Script 3
#    - Tracks every trade: entry price, exit price, profit/loss
#    - Shows final performance stats & draws an equity curve
#
#  Run it AFTER 03_strategy.py:
#    python 04_backtest.py
# ============================================================

import pandas as pd
import ta
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# ----------------------------------------------------------
# STEP 1: Load data and recalculate indicators fresh
# ----------------------------------------------------------
print("📂 Loading EUR/USD data...")
data = pd.read_csv("data/EURUSD_daily.csv", index_col=0, parse_dates=True, header=[0,1])
data.columns = data.columns.get_level_values(0)
data = data.loc[:, ~data.columns.duplicated()]
close = data["Close"].astype(float)

data["EMA_9"]  = ta.trend.ema_indicator(close, window=9)
data["EMA_21"] = ta.trend.ema_indicator(close, window=21)
data["RSI"]    = ta.momentum.rsi(close, window=14)
data.dropna(inplace=True)

print("✅ Data & indicators ready")

# ----------------------------------------------------------
# STEP 2: Backtest settings
# ----------------------------------------------------------
STARTING_CAPITAL = 10_000   # USD — how much we start with
RISK_PER_TRADE   = 0.02     # 2% risk per trade (standard rule)
LOT_SIZE         = 10_000   # 1 mini lot = 10,000 units of base currency

# ----------------------------------------------------------
# STEP 3: Run the simulation
# ----------------------------------------------------------
capital      = STARTING_CAPITAL
position     = None          # None = no open trade
entry_price  = 0
trades       = []            # log of completed trades
equity_curve = [capital]     # tracks our balance over time
dates_curve  = [data.index[0]]

print("\n🔄 Running backtest simulation...\n")

for i in range(1, len(data)):
    row       = data.iloc[i]
    prev      = data.iloc[i - 1]
    price     = float(row["Close"])
    date      = data.index[i]

    ema9_now  = float(row["EMA_9"])
    ema9_prev = float(prev["EMA_9"])
    ema21_now = float(row["EMA_21"])
    ema21_prev= float(prev["EMA_21"])
    rsi       = float(row["RSI"])

    # --- BUY signal ---
    buy_signal  = (ema9_prev <= ema21_prev) and (ema9_now > ema21_now) and (rsi < 60)
    # --- SELL signal ---
    sell_signal = (ema9_prev >= ema21_prev) and (ema9_now < ema21_now) and (rsi > 40)

    # If we have no open trade and see a BUY → open a long position
    if buy_signal and position is None:
        position    = "LONG"
        entry_price = price
        trade_size  = (capital * RISK_PER_TRADE)   # dollars risked

    # If we have an open trade and see a SELL → close it
    elif sell_signal and position == "LONG":
        exit_price = price
        pnl_pips   = (exit_price - entry_price) * 10_000  # pip calculation
        pnl_dollars = round(pnl_pips * (LOT_SIZE / 10_000) * (capital * RISK_PER_TRADE / 100), 2)
        # Simplified P&L: % move × capital at risk
        pct_move   = (exit_price - entry_price) / entry_price
        pnl_dollars = round(pct_move * capital * RISK_PER_TRADE * 10, 2)  # scaled by leverage factor

        capital   += pnl_dollars
        position   = None

        trades.append({
            "Entry Date"  : data.index[i - 1],
            "Exit Date"   : date,
            "Entry Price" : round(entry_price, 5),
            "Exit Price"  : round(exit_price, 5),
            "P&L ($)"     : pnl_dollars,
            "Result"      : "✅ WIN" if pnl_dollars > 0 else "❌ LOSS"
        })

    equity_curve.append(capital)
    dates_curve.append(date)

# ----------------------------------------------------------
# STEP 4: Performance Report
# ----------------------------------------------------------
trades_df = pd.DataFrame(trades)

total_trades = len(trades_df)
if total_trades == 0:
    print("⚠️  No completed trades found. Try a longer date range.")
else:
    wins       = len(trades_df[trades_df["P&L ($)"] > 0])
    losses     = len(trades_df[trades_df["P&L ($)"] <= 0])
    win_rate   = round((wins / total_trades) * 100, 1)
    total_pnl  = round(trades_df["P&L ($)"].sum(), 2)
    avg_win    = round(trades_df[trades_df["P&L ($)"] > 0]["P&L ($)"].mean(), 2) if wins > 0 else 0
    avg_loss   = round(trades_df[trades_df["P&L ($)"] <= 0]["P&L ($)"].mean(), 2) if losses > 0 else 0
    final_cap  = round(capital, 2)
    return_pct = round(((final_cap - STARTING_CAPITAL) / STARTING_CAPITAL) * 100, 2)

    print("=" * 52)
    print("         📊  BACKTEST RESULTS — EUR/USD")
    print("=" * 52)
    print(f"  Starting Capital   : ${STARTING_CAPITAL:,.2f}")
    print(f"  Final Capital      : ${final_cap:,.2f}")
    print(f"  Total Return       : {return_pct:+.2f}%")
    print(f"  Total Trades       : {total_trades}")
    print(f"  Wins               : {wins}  |  Losses: {losses}")
    print(f"  Win Rate           : {win_rate}%")
    print(f"  Avg Win            : ${avg_win:,.2f}")
    print(f"  Avg Loss           : ${avg_loss:,.2f}")
    print("=" * 52)

    print("\n📋 Trade Log:\n")
    print(trades_df.to_string(index=False))

    # Save trade log
    trades_df.to_csv("results/trade_log.csv", index=False)
    print("\n💾 Trade log saved to: results/trade_log.csv")

# ----------------------------------------------------------
# STEP 5: Draw Equity Curve
# ----------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=False)
fig.suptitle("EUR/USD Backtest Results — EMA Crossover + RSI Filter", fontsize=13, fontweight="bold")

# Equity curve
ax1.plot(dates_curve, equity_curve, color="royalblue", linewidth=1.5, label="Portfolio Value")
ax1.axhline(STARTING_CAPITAL, color="gray", linestyle="--", linewidth=0.8, label="Starting Capital")
ax1.fill_between(dates_curve, STARTING_CAPITAL, equity_curve,
                 where=[e >= STARTING_CAPITAL for e in equity_curve],
                 alpha=0.15, color="green", label="Profit zone")
ax1.fill_between(dates_curve, STARTING_CAPITAL, equity_curve,
                 where=[e < STARTING_CAPITAL for e in equity_curve],
                 alpha=0.15, color="red", label="Loss zone")
ax1.set_ylabel("Portfolio Value ($)")
ax1.set_title("Equity Curve")
ax1.legend()
ax1.grid(True, alpha=0.3)
ax1.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))

# Trade P&L bar chart
if total_trades > 0:
    colors = ["green" if p > 0 else "red" for p in trades_df["P&L ($)"]]
    ax2.bar(range(len(trades_df)), trades_df["P&L ($)"], color=colors, alpha=0.7)
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_xlabel("Trade Number")
    ax2.set_ylabel("Profit / Loss ($)")
    ax2.set_title("Individual Trade Results")
    ax2.grid(True, alpha=0.3, axis="y")

plt.tight_layout()
chart_path = "results/backtest_results.png"
plt.savefig(chart_path, dpi=150)
print(f"\n📈 Chart saved to: {chart_path}")
plt.close()

print("\n🎉 Backtest complete! Check results/ for your charts and trade log.")
print("\n💡 Next steps:")
print("   - Tweak the EMA windows (try 5/20 or 10/50)")
print("   - Add a stop-loss rule")
print("   - Test on a different pair (GBP/USD, USD/JPY)")
