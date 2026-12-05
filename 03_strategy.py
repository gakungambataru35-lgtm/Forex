# ============================================================
#  SCRIPT 3: Your First Simple Forex Strategy
#  forex_bot / 03_strategy.py
#
#  STRATEGY: EMA Crossover + RSI Filter
#  ─────────────────────────────────────
#  BUY  when: EMA9 crosses ABOVE EMA21  AND  RSI < 60
#  SELL when: EMA9 crosses BELOW EMA21  AND  RSI > 40
#
#  This script generates signals (BUY/SELL/HOLD) for each day
#  and prints a summary. Script 04 will backtest the results.
#
#  Run it:
#    python 03_strategy.py
# ============================================================

import pandas as pd
import ta

# ----------------------------------------------------------
# STEP 1: Load data
# ----------------------------------------------------------
print("📂 Loading EUR/USD data...")
data = pd.read_csv("data/EURUSD_daily.csv", index_col=0, parse_dates=True, header=[0,1])
data.columns = data.columns.get_level_values(0)
data = data.loc[:, ~data.columns.duplicated()]
close = data["Close"].astype(float)

# ----------------------------------------------------------
# STEP 2: Calculate indicators
# ----------------------------------------------------------
data["EMA_9"]  = ta.trend.ema_indicator(close, window=9)
data["EMA_21"] = ta.trend.ema_indicator(close, window=21)
data["RSI"]    = ta.momentum.rsi(close, window=14)
print("✅ Indicators ready")

# ----------------------------------------------------------
# STEP 3: Generate BUY / SELL signals
# ----------------------------------------------------------
# .shift(1) = look at YESTERDAY's value
# This avoids "cheating" by using today's data to decide today's trade

data["Signal"] = "HOLD"  # default = do nothing

for i in range(1, len(data)):
    ema9_today      = data["EMA_9"].iloc[i]
    ema9_yesterday  = data["EMA_9"].iloc[i - 1]
    ema21_today     = data["EMA_21"].iloc[i]
    ema21_yesterday = data["EMA_21"].iloc[i - 1]
    rsi             = data["RSI"].iloc[i]

    # BUY condition: EMA9 just crossed ABOVE EMA21, and RSI not overbought
    if (ema9_yesterday <= ema21_yesterday) and (ema9_today > ema21_today) and (rsi < 60):
        data.at[data.index[i], "Signal"] = "BUY"

    # SELL condition: EMA9 just crossed BELOW EMA21, and RSI not oversold
    elif (ema9_yesterday >= ema21_yesterday) and (ema9_today < ema21_today) and (rsi > 40):
        data.at[data.index[i], "Signal"] = "SELL"

# ----------------------------------------------------------
# STEP 4: Show all BUY and SELL signals
# ----------------------------------------------------------
signals = data[data["Signal"] != "HOLD"][["Close", "EMA_9", "EMA_21", "RSI", "Signal"]]

print(f"\n📋 Total signals generated: {len(signals)}")
print(f"   BUY  signals: {len(signals[signals['Signal'] == 'BUY'])}")
print(f"   SELL signals: {len(signals[signals['Signal'] == 'SELL'])}")
print("\n📅 All signals:\n")
print(signals.to_string())

# ----------------------------------------------------------
# STEP 5: Save signals to CSV
# ----------------------------------------------------------
signals.to_csv("data/signals.csv")
print("\n💾 Signals saved to: data/signals.csv")

# ----------------------------------------------------------
# A simple explanation of what just happened
# ----------------------------------------------------------
print("""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
📖 WHAT THIS STRATEGY DOES (plain English):

  Imagine two lines drawn on a price chart:
   • Blue line  (EMA 9)  = short-term average of last 9 days
   • Orange line (EMA 21) = medium-term average of last 21 days

  When the BLUE line crosses UP through the ORANGE line
  → price is gaining short-term momentum → we BUY

  When the BLUE line crosses DOWN through the ORANGE line
  → price is losing momentum → we SELL

  The RSI filter stops us from buying when price is already
  too high, and from selling when price is already too low.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
""")

print("🎉 Script 3 complete! Run 04_backtest.py to see how profitable this strategy was.")
