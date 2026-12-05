# ============================================================
#  SCRIPT 1: Get Real EUR/USD Forex Data
#  forex_bot / 01_get_data.py
#
#  What this does:
#    - Downloads 1 year of EUR/USD daily price data (free!)
#    - Shows you the last 10 candles (open, high, low, close)
#    - Saves the data to a CSV file in your /data folder
#
#  Run it: open terminal in VS Code and type:
#    python 01_get_data.py
# ============================================================

import yfinance as yf
import pandas as pd

# ----------------------------------------------------------
# STEP 1: Download EUR/USD data
# ----------------------------------------------------------
# "EURUSD=X" is Yahoo Finance's code for the EUR/USD pair
# period="1y" means last 1 year
# interval="1d" means daily candles (1 candle = 1 day)

print("📡 Downloading EUR/USD data...")

data = yf.download("EURUSD=X", period="1y", interval="1d", auto_adjust=True)

# Flatten multi-level column headers that newer yfinance versions create
if isinstance(data.columns, pd.MultiIndex):
    data.columns = data.columns.get_level_values(0)

# ----------------------------------------------------------
# STEP 2: Clean up the data
# ----------------------------------------------------------
# Drop any empty rows (some weekends or holidays have no data)
data.dropna(inplace=True)

# ----------------------------------------------------------
# STEP 3: Show the last 10 candles in the terminal
# ----------------------------------------------------------
print("\n✅ Download complete! Here are the last 10 daily candles:\n")
print(data.tail(10))

# ----------------------------------------------------------
# STEP 4: Show some basic statistics
# ----------------------------------------------------------
print("\n📊 Basic Stats:")
print(f"  Total candles (days) downloaded : {len(data)}")
print(f"  Date range                       : {data.index[0].date()} → {data.index[-1].date()}")
print(f"  Highest closing price            : {data['Close'].max():.5f}")
print(f"  Lowest closing price             : {data['Close'].min():.5f}")

# ----------------------------------------------------------
# STEP 5: Save to CSV file
# ----------------------------------------------------------
save_path = "data/EURUSD_daily.csv"
data.to_csv(save_path)
print(f"\n💾 Data saved to: {save_path}")
print("\n🎉 Script 1 complete! Move on to 02_indicators.py next.")
