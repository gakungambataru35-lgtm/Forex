# ============================================================
#  SCRIPT 6: Two-Way Trading (Long + Short) + Trend Filter
#  forex_bot / 06_long_short_trend.py
#
#  WHAT'S NEW IN THIS SCRIPT:
#    1. 3-Year Historical Data: 770+ candles instead of 260
#       gives a statistically significant sample size of trades.
#    2. Macro Trend Filter (200 EMA):
#       - NEVER buy in a macro downtrend (Price < 200 EMA).
#       - NEVER sell/short in a macro uptrend (Price > 200 EMA).
#    3. Two-Way Trading (Long & Short):
#       - Long: profit when price goes up.
#       - Short: profit when price goes down.
#    4. Dynamic ATR SL/TP on both sides with 1:2 Risk-Reward.
# ============================================================

import os
import pandas as pd
import yfinance as yf
import ta
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

DATA_PATH = "data/EURUSD_3y_daily.csv"

# ----------------------------------------------------------
# STEP 1: Fetch or load 3 years of daily data
# ----------------------------------------------------------
if not os.path.exists(DATA_PATH):
    print("📡 Downloading 3 years of EUR/USD daily data...")
    raw_data = yf.download("EURUSD=X", period="3y", interval="1d")
    raw_data.dropna(inplace=True)
    raw_data.to_csv(DATA_PATH)
    print(f"💾 Saved {len(raw_data)} candles to {DATA_PATH}")

print("📂 Loading 3-year EUR/USD data...")
try:
    data = pd.read_csv(DATA_PATH, index_col=0, parse_dates=True, header=[0, 1])
    data.columns = data.columns.get_level_values(0)
except Exception:
    data = pd.read_csv(DATA_PATH, index_col=0, parse_dates=True)

data = data.loc[:, ~data.columns.duplicated()]
close = data["Close"].astype(float)
high  = data["High"].astype(float)
low   = data["Low"].astype(float)

# ----------------------------------------------------------
# STEP 2: Compute Indicators
# ----------------------------------------------------------
data["EMA_9"]   = ta.trend.ema_indicator(close, window=9)
data["EMA_21"]  = ta.trend.ema_indicator(close, window=21)
data["EMA_200"] = ta.trend.ema_indicator(close, window=200)
data["RSI"]     = ta.momentum.rsi(close, window=14)
data["ATR"]     = ta.volatility.average_true_range(high, low, close, window=14)

# Drop rows before 200 EMA warms up
data = data.dropna().copy()
print(f"✅ Indicators calculated. Active trading days: {len(data)}")

# ----------------------------------------------------------
# STEP 3: Generate Signals
# ----------------------------------------------------------
data["prev_EMA_9"]  = data["EMA_9"].shift(1)
data["prev_EMA_21"] = data["EMA_21"].shift(1)

data["Signal"] = "HOLD"

# LONG Signal: Fast EMA crosses ABOVE Slow EMA + Price ABOVE 200 EMA + RSI not overbought
long_cond = (
    (data["EMA_9"] > data["EMA_21"]) &
    (data["prev_EMA_9"] <= data["prev_EMA_21"]) &
    (data["Close"] > data["EMA_200"]) &
    (data["RSI"] < 70)
)

# SHORT Signal: Fast EMA crosses BELOW Slow EMA + Price BELOW 200 EMA + RSI not oversold
short_cond = (
    (data["EMA_9"] < data["EMA_21"]) &
    (data["prev_EMA_9"] >= data["prev_EMA_21"]) &
    (data["Close"] < data["EMA_200"]) &
    (data["RSI"] > 30)
)

data.loc[long_cond, "Signal"]  = "BUY_LONG"
data.loc[short_cond, "Signal"] = "SELL_SHORT"

# ----------------------------------------------------------
# STEP 4: Simulation Settings
# ----------------------------------------------------------
STARTING_CAPITAL = 10_000.0
RISK_PER_TRADE   = 0.01      # 1% risk per trade
SL_ATR           = 1.5       # 1.5x ATR stop loss
TP_ATR           = 3.0       # 3.0x ATR take profit (1:2 R:R)

capital      = STARTING_CAPITAL
position     = None          # None, "LONG", or "SHORT"
entry_price  = 0.0
stop_loss    = 0.0
take_profit  = 0.0
units        = 0
entry_date   = None

trade_log    = []
equity_curve = [capital]
equity_dates = [data.index[0]]

# ----------------------------------------------------------
# STEP 5: Run the Backtest Simulation
# ----------------------------------------------------------
print("🔄 Running simulation across 3 years of market data...")

for date, row in data.iterrows():
    price = float(row["Close"])
    atr   = float(row["ATR"])
    signal = row["Signal"]

    # 1. Check existing position for SL/TP exit
    if position == "LONG":
        if price <= stop_loss:
            pnl = (stop_loss - entry_price) * units
            capital += pnl
            trade_log.append({
                "Type": "LONG", "Entry Date": entry_date, "Exit Date": date,
                "Entry": round(entry_price, 5), "Exit": round(stop_loss, 5),
                "Reason": "🛑 STOP-LOSS", "P&L ($)": round(pnl, 2), "Result": "❌ LOSS"
            })
            position = None
        elif price >= take_profit:
            pnl = (take_profit - entry_price) * units
            capital += pnl
            trade_log.append({
                "Type": "LONG", "Entry Date": entry_date, "Exit Date": date,
                "Entry": round(entry_price, 5), "Exit": round(take_profit, 5),
                "Reason": "🎯 TAKE-PROFIT", "P&L ($)": round(pnl, 2), "Result": "✅ WIN"
            })
            position = None

    elif position == "SHORT":
        if price >= stop_loss:
            pnl = (entry_price - stop_loss) * units
            capital += pnl
            trade_log.append({
                "Type": "SHORT", "Entry Date": entry_date, "Exit Date": date,
                "Entry": round(entry_price, 5), "Exit": round(stop_loss, 5),
                "Reason": "🛑 STOP-LOSS", "P&L ($)": round(pnl, 2), "Result": "❌ LOSS"
            })
            position = None
        elif price <= take_profit:
            pnl = (entry_price - take_profit) * units
            capital += pnl
            trade_log.append({
                "Type": "SHORT", "Entry Date": entry_date, "Exit Date": date,
                "Entry": round(entry_price, 5), "Exit": round(take_profit, 5),
                "Reason": "🎯 TAKE-PROFIT", "P&L ($)": round(pnl, 2), "Result": "✅ WIN"
            })
            position = None

    # 2. Check for new entries if flat
    if position is None:
        risk_dollars = capital * RISK_PER_TRADE

        if signal == "BUY_LONG":
            sl_dist = atr * SL_ATR
            tp_dist = atr * TP_ATR
            units = max(round(risk_dollars / sl_dist), 1)
            entry_price = price
            stop_loss   = price - sl_dist
            take_profit = price + tp_dist
            entry_date  = date
            position    = "LONG"

        elif signal == "SELL_SHORT":
            sl_dist = atr * SL_ATR
            tp_dist = atr * TP_ATR
            units = max(round(risk_dollars / sl_dist), 1)
            entry_price = price
            stop_loss   = price + sl_dist
            take_profit = price - tp_dist
            entry_date  = date
            position    = "SHORT"

    # Track mark-to-market equity
    if position == "LONG":
        unrealized = (price - entry_price) * units
        equity_curve.append(capital + unrealized)
    elif position == "SHORT":
        unrealized = (entry_price - price) * units
        equity_curve.append(capital + unrealized)
    else:
        equity_curve.append(capital)
    equity_dates.append(date)

# Close position if still open at the end
if position is not None:
    last_price = float(data["Close"].iloc[-1])
    if position == "LONG":
        pnl = (last_price - entry_price) * units
    else:
        pnl = (entry_price - last_price) * units
    capital += pnl
    trade_log.append({
        "Type": position, "Entry Date": entry_date, "Exit Date": data.index[-1],
        "Entry": round(entry_price, 5), "Exit": round(last_price, 5),
        "Reason": "📅 END OF DATA", "P&L ($)": round(pnl, 2),
        "Result": "✅ WIN" if pnl > 0 else "❌ LOSS"
    })

# ----------------------------------------------------------
# STEP 6: Performance Metrics Calculation
# ----------------------------------------------------------
trade_df = pd.DataFrame(trade_log)
total_trades = len(trade_df)
wins = trade_df[trade_df["Result"] == "✅ WIN"] if total_trades > 0 else pd.DataFrame()
losses = trade_df[trade_df["Result"] == "❌ LOSS"] if total_trades > 0 else pd.DataFrame()

win_rate = (len(wins) / total_trades * 100) if total_trades > 0 else 0
total_return = ((capital - STARTING_CAPITAL) / STARTING_CAPITAL) * 100

gross_profit = wins["P&L ($)"].sum() if len(wins) > 0 else 0
gross_loss   = abs(losses["P&L ($)"].sum()) if len(losses) > 0 else 0
profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else float("inf")

# Max Drawdown calculation
eq_series = pd.Series(equity_curve)
rolling_max = eq_series.cummax()
drawdowns = (eq_series - rolling_max) / rolling_max * 100
max_drawdown = abs(drawdowns.min())

print("\n" + "=" * 58)
print("     📊 SCRIPT 6 BACKTEST: 3-YEAR EUR/USD TWO-WAY TRADING")
print("=" * 58)
print(f"  Starting Capital : ${STARTING_CAPITAL:,.2f}")
print(f"  Final Capital    : ${capital:,.2f}")
print(f"  Total Return     : {total_return:+.2f}%")
print(f"  Total Trades     : {total_trades}")
print(f"  Wins / Losses    : {len(wins)} Wins | {len(losses)} Losses")
print(f"  Win Rate         : {win_rate:.1f}%")
print(f"  Profit Factor    : {profit_factor:.2f}")
print(f"  Max Drawdown     : {max_drawdown:.2f}%")
if len(wins) > 0 and len(losses) > 0:
    avg_win = wins["P&L ($)"].mean()
    avg_loss = abs(losses["P&L ($)"].mean())
    print(f"  Avg Win / Loss   : ${avg_win:,.2f} / ${avg_loss:,.2f} (R:R 1:{avg_win/avg_loss:.2f})")
print("=" * 58)

if total_trades > 0:
    print("\n📋 Recent Trade Samples:")
    print(trade_df.tail(8).to_string(index=False))

# ----------------------------------------------------------
# STEP 7: Plot Equity Curve & Save Chart
# ----------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), gridspec_kw={'height_ratios': [2.5, 1]})

# Equity Curve
ax1.plot(equity_dates, equity_curve, color="#2563eb", linewidth=2, label="Portfolio Equity ($)")
ax1.axhline(STARTING_CAPITAL, color="gray", linestyle="--", alpha=0.7, label="Initial $10k")
ax1.fill_between(equity_dates, STARTING_CAPITAL, equity_curve,
                 where=[e >= STARTING_CAPITAL for e in equity_curve],
                 alpha=0.15, color="green")
ax1.fill_between(equity_dates, STARTING_CAPITAL, equity_curve,
                 where=[e < STARTING_CAPITAL for e in equity_curve],
                 alpha=0.15, color="red")
ax1.set_title("EUR/USD Two-Way Bot: 200 EMA Filter + ATR Stops (3-Year Backtest)", fontsize=13, fontweight='bold')
ax1.set_ylabel("Portfolio Balance (USD)")
ax1.legend(loc="upper left")
ax1.grid(alpha=0.3)

# Drawdown Curve
ax2.plot(equity_dates, drawdowns, color="#dc2626", linewidth=1.5, label="Drawdown (%)")
ax2.fill_between(equity_dates, 0, drawdowns, color="#dc2626", alpha=0.2)
ax2.set_ylabel("Drawdown %")
ax2.set_xlabel("Date")
ax2.grid(alpha=0.3)
ax2.legend(loc="lower left")

for ax in (ax1, ax2):
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

plt.tight_layout()
os.makedirs("results", exist_ok=True)
chart_file = "results/backtest_06_long_short.png"
plt.savefig(chart_file, dpi=150)
plt.close()

if total_trades > 0:
    trade_df.to_csv("results/trade_log_06.csv", index=False)
    print(f"\n💾 Full trade log saved to results/trade_log_06.csv")

print(f"📈 Performance chart saved to {chart_file}")
