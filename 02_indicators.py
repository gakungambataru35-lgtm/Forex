# ============================================================
#  SCRIPT 2: Add Technical Indicators to EUR/USD Data
#  forex_bot / 02_indicators.py
#
#  What this does:
#    - Loads the EUR/USD data you saved in Script 1
#    - Calculates 3 key indicators: EMA, RSI, MACD
#    - Shows you what the numbers look like
#    - Plots a chart so you can SEE the indicators
#
#  Run it AFTER 01_get_data.py:
#    python 02_indicators.py
# ============================================================

import pandas as pd
import ta                        # Technical Analysis library
import matplotlib
matplotlib.use("Agg")            # Non-interactive backend — saves to file instead of opening a window
import matplotlib.pyplot as plt  # For drawing charts

# ----------------------------------------------------------
# STEP 1: Load the data we saved in Script 1
# ----------------------------------------------------------
print("📂 Loading EUR/USD data...")
data = pd.read_csv("data/EURUSD_daily.csv", index_col=0, parse_dates=True, header=[0,1])

# Flatten multi-level columns (yfinance saves them with two header rows)
data.columns = data.columns.get_level_values(0)
# Drop any duplicate column names, keep first
data = data.loc[:, ~data.columns.duplicated()]

# We only need the Close price for most indicators
close = data["Close"].astype(float)  # ensure numeric

# ----------------------------------------------------------
# STEP 2: Calculate EMA (Exponential Moving Average)
# ----------------------------------------------------------
# EMA = a moving average that gives more weight to recent prices
# EMA 9  = short-term trend (reacts quickly)
# EMA 21 = medium-term trend (reacts slower)
# When EMA9 crosses ABOVE EMA21 → possible BUY signal
# When EMA9 crosses BELOW EMA21 → possible SELL signal

data["EMA_9"]  = ta.trend.ema_indicator(close, window=9)
data["EMA_21"] = ta.trend.ema_indicator(close, window=21)
print("✅ EMA 9 & EMA 21 calculated")

# ----------------------------------------------------------
# STEP 3: Calculate RSI (Relative Strength Index)
# ----------------------------------------------------------
# RSI = measures if price is overbought or oversold
# RSI > 70  → overbought → price may fall soon → consider SELLING
# RSI < 30  → oversold   → price may rise soon → consider BUYING
# RSI = 50  → neutral, no strong signal

data["RSI"] = ta.momentum.rsi(close, window=14)
print("✅ RSI (14) calculated")

# ----------------------------------------------------------
# STEP 4: Calculate MACD
# ----------------------------------------------------------
# MACD = Moving Average Convergence Divergence
# It has two lines:
#   MACD Line    = fast EMA minus slow EMA
#   Signal Line  = EMA of the MACD line
# When MACD crosses ABOVE Signal → BUY
# When MACD crosses BELOW Signal → SELL

macd = ta.trend.MACD(close)
data["MACD"]        = macd.macd()
data["MACD_Signal"] = macd.macd_signal()
data["MACD_Hist"]   = macd.macd_diff()   # histogram (difference between the two lines)
print("✅ MACD calculated")

# ----------------------------------------------------------
# STEP 5: Show the last 5 rows with all indicators
# ----------------------------------------------------------
print("\n📊 Last 5 rows with indicators:\n")
print(data[["Close", "EMA_9", "EMA_21", "RSI", "MACD", "MACD_Signal"]].tail(5).to_string())

# ----------------------------------------------------------
# STEP 6: Plot the chart
# ----------------------------------------------------------
print("\n📈 Drawing chart...")

fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
fig.suptitle("EUR/USD — Price + Indicators", fontsize=14, fontweight="bold")

# --- Chart 1: Price + EMAs ---
ax1.plot(data.index, data["Close"],  label="Close Price", color="black",  linewidth=1.2)
ax1.plot(data.index, data["EMA_9"],  label="EMA 9",       color="blue",   linewidth=1)
ax1.plot(data.index, data["EMA_21"], label="EMA 21",      color="orange", linewidth=1)
ax1.set_ylabel("Price (USD)")
ax1.legend(loc="upper left")
ax1.grid(True, alpha=0.3)

# --- Chart 2: RSI ---
ax2.plot(data.index, data["RSI"], label="RSI (14)", color="purple", linewidth=1)
ax2.axhline(70, color="red",   linestyle="--", linewidth=0.8, label="Overbought (70)")
ax2.axhline(30, color="green", linestyle="--", linewidth=0.8, label="Oversold (30)")
ax2.axhline(50, color="gray",  linestyle=":",  linewidth=0.8)
ax2.set_ylabel("RSI")
ax2.set_ylim(0, 100)
ax2.legend(loc="upper left")
ax2.grid(True, alpha=0.3)

# --- Chart 3: MACD ---
ax3.plot(data.index, data["MACD"],        label="MACD",        color="blue",   linewidth=1)
ax3.plot(data.index, data["MACD_Signal"], label="Signal Line", color="orange", linewidth=1)
ax3.bar(data.index,  data["MACD_Hist"],   label="Histogram",
        color=data["MACD_Hist"].apply(lambda x: "green" if x >= 0 else "red"),
        alpha=0.4, width=1)
ax3.axhline(0, color="black", linewidth=0.8)
ax3.set_ylabel("MACD")
ax3.set_xlabel("Date")
ax3.legend(loc="upper left")
ax3.grid(True, alpha=0.3)

plt.tight_layout()

# Save the chart to your results folder
chart_path = "results/EURUSD_indicators.png"
plt.savefig(chart_path, dpi=150)
print(f"💾 Chart saved to: {chart_path}")

print("\n🎉 Script 2 complete! Move on to 03_strategy.py next.")
