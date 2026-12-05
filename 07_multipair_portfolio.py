# ============================================================
#  SCRIPT 7: Multi-Pair Forex Portfolio Simulation
#  forex_bot / 07_multipair_portfolio.py
#
#  WHY MULTI-PAIR TRADING IS INSTITUTIONAL STANDARD:
#    Single pairs experience long flat or choppy periods.
#    When EUR/USD is sideways, GBP/USD or USD/JPY might be
#    in a beautiful clean trend.
#
#    Trading a non-correlated basket:
#      1. Reduces portfolio drawdown (risk diversification).
#      2. Increases trading frequency and capital efficiency.
#      3. Creates a much smoother equity curve.
#
#  PAIRS TESTED (3-Year Daily):
#    • EUR/USD  (Euro / US Dollar)
#    • GBP/USD  (British Pound / US Dollar)
#    • USD/JPY  (US Dollar / Japanese Yen)
#    • AUD/USD  (Australian Dollar / US Dollar)
# ============================================================

import os
import pandas as pd
import yfinance as yf
import ta
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

PAIRS = {
    "EUR/USD": "EURUSD=X",
    "GBP/USD": "GBPUSD=X",
    "USD/JPY": "USDJPY=X",
    "AUD/USD": "AUDUSD=X"
}

os.makedirs("data", exist_ok=True)
os.makedirs("results", exist_ok=True)

# ----------------------------------------------------------
# STEP 1: Download & prepare data for each pair
# ----------------------------------------------------------
pair_dfs = {}

for name, ticker in PAIRS.items():
    csv_file = f"data/{name.replace('/', '')}_3y_daily.csv"
    if not os.path.exists(csv_file):
        print(f"📡 Downloading 3 years for {name} ({ticker})...")
        df = yf.download(ticker, period="3y", interval="1d")
        df.dropna(inplace=True)
        df.to_csv(csv_file)
    
    # Load and clean
    try:
        raw = pd.read_csv(csv_file, index_col=0, parse_dates=True, header=[0, 1])
        raw.columns = raw.columns.get_level_values(0)
    except Exception:
        raw = pd.read_csv(csv_file, index_col=0, parse_dates=True)
    
    raw = raw.loc[:, ~raw.columns.duplicated()]
    close = raw["Close"].astype(float)
    high  = raw["High"].astype(float)
    low   = raw["Low"].astype(float)

    raw["EMA_9"]   = ta.trend.ema_indicator(close, window=9)
    raw["EMA_21"]  = ta.trend.ema_indicator(close, window=21)
    raw["EMA_200"] = ta.trend.ema_indicator(close, window=200)
    raw["RSI"]     = ta.momentum.rsi(close, window=14)
    raw["ATR"]     = ta.volatility.average_true_range(high, low, close, window=14)

    raw.dropna(inplace=True)
    raw["prev_EMA_9"]  = raw["EMA_9"].shift(1)
    raw["prev_EMA_21"] = raw["EMA_21"].shift(1)

    raw["Signal"] = "HOLD"
    long_cond = (
        (raw["EMA_9"] > raw["EMA_21"]) &
        (raw["prev_EMA_9"] <= raw["prev_EMA_21"]) &
        (raw["Close"] > raw["EMA_200"]) &
        (raw["RSI"] < 70)
    )
    short_cond = (
        (raw["EMA_9"] < raw["EMA_21"]) &
        (raw["prev_EMA_9"] >= raw["prev_EMA_21"]) &
        (raw["Close"] < raw["EMA_200"]) &
        (raw["RSI"] > 30)
    )
    raw.loc[long_cond, "Signal"]  = "BUY_LONG"
    raw.loc[short_cond, "Signal"] = "SELL_SHORT"

    pair_dfs[name] = raw
    print(f"✅ {name}: {len(raw)} active trading days prepared.")

# Find common date index across all pairs
common_dates = sorted(list(set.intersection(*[set(df.index) for df in pair_dfs.values()])))
print(f"\n🔄 Simulating unified portfolio across {len(common_dates)} shared market days...")

# ----------------------------------------------------------
# STEP 2: Portfolio Simulation Settings
# ----------------------------------------------------------
STARTING_CAPITAL = 10_000.0
RISK_PER_TRADE   = 0.01      # 1% account risk per trade
SL_ATR           = 1.5
TP_ATR           = 3.0       # 1:2 R:R

capital = STARTING_CAPITAL
positions = {name: None for name in PAIRS}   # track open trade per pair
trade_log = []
equity_curve = []
equity_dates = []

# Helper: calculate PnL in USD
def calc_pnl(pair, side, entry_p, exit_p, units):
    if "JPY" in pair:
        # USD is base, JPY is quote -> PnL in USD = PnL in JPY / exit_price
        if side == "LONG":
            return ((exit_p - entry_p) * units) / exit_p
        else:
            return ((entry_p - exit_p) * units) / exit_p
    else:
        # USD is quote -> PnL in USD = price diff * units
        if side == "LONG":
            return (exit_p - entry_p) * units
        else:
            return (entry_p - exit_p) * units

# ----------------------------------------------------------
# STEP 3: Step day-by-day across all pairs simultaneously
# ----------------------------------------------------------
for date in common_dates:
    for pair in PAIRS:
        df = pair_dfs[pair]
        if date not in df.index:
            continue
        row = df.loc[date]
        price = float(row["Close"])
        atr   = float(row["ATR"])
        sig   = row["Signal"]
        pos   = positions[pair]

        # 1. Manage active position for this pair
        if pos is not None:
            hit_sl = False
            hit_tp = False
            exit_p = 0.0

            if pos["side"] == "LONG":
                if price <= pos["sl"]:
                    hit_sl = True
                    exit_p = pos["sl"]
                elif price >= pos["tp"]:
                    hit_tp = True
                    exit_p = pos["tp"]
            elif pos["side"] == "SHORT":
                if price >= pos["sl"]:
                    hit_sl = True
                    exit_p = pos["sl"]
                elif price <= pos["tp"]:
                    hit_tp = True
                    exit_p = pos["tp"]

            if hit_sl or hit_tp:
                reason = "🎯 TAKE-PROFIT" if hit_tp else "🛑 STOP-LOSS"
                pnl = calc_pnl(pair, pos["side"], pos["entry"], exit_p, pos["units"])
                capital += pnl
                trade_log.append({
                    "Pair": pair, "Side": pos["side"], "Entry Date": pos["date"], "Exit Date": date,
                    "Entry": round(pos["entry"], 5), "Exit": round(exit_p, 5),
                    "Reason": reason, "P&L ($)": round(pnl, 2),
                    "Result": "✅ WIN" if pnl > 0 else "❌ LOSS"
                })
                positions[pair] = None

        # 2. Check for new entry if flat in this pair
        if positions[pair] is None:
            risk_dollars = capital * RISK_PER_TRADE
            sl_dist = atr * SL_ATR
            tp_dist = atr * TP_ATR

            # Position sizing
            if "JPY" in pair:
                units = max(round((risk_dollars * price) / sl_dist), 1)
            else:
                units = max(round(risk_dollars / sl_dist), 1)

            if sig == "BUY_LONG":
                positions[pair] = {
                    "side": "LONG", "entry": price, "units": units,
                    "sl": price - sl_dist, "tp": price + tp_dist, "date": date
                }
            elif sig == "SELL_SHORT":
                positions[pair] = {
                    "side": "SHORT", "entry": price, "units": units,
                    "sl": price + sl_dist, "tp": price - tp_dist, "date": date
                }

    # Mark-to-market total portfolio equity
    unrealized_total = 0.0
    for pair, pos in positions.items():
        if pos is not None and date in pair_dfs[pair].index:
            cur_price = float(pair_dfs[pair].loc[date, "Close"])
            unrealized_total += calc_pnl(pair, pos["side"], pos["entry"], cur_price, pos["units"])
    
    equity_curve.append(capital + unrealized_total)
    equity_dates.append(date)

# Close any residual positions at end of backtest
last_date = common_dates[-1]
for pair, pos in positions.items():
    if pos is not None:
        last_price = float(pair_dfs[pair].loc[last_date, "Close"])
        pnl = calc_pnl(pair, pos["side"], pos["entry"], last_price, pos["units"])
        capital += pnl
        trade_log.append({
            "Pair": pair, "Side": pos["side"], "Entry Date": pos["date"], "Exit Date": last_date,
            "Entry": round(pos["entry"], 5), "Exit": round(last_price, 5),
            "Reason": "📅 END OF DATA", "P&L ($)": round(pnl, 2),
            "Result": "✅ WIN" if pnl > 0 else "❌ LOSS"
        })
        positions[pair] = None

# ----------------------------------------------------------
# STEP 4: Comprehensive Portfolio Performance Breakdown
# ----------------------------------------------------------
trade_df = pd.DataFrame(trade_log)
total_trades = len(trade_df)
wins = trade_df[trade_df["Result"] == "✅ WIN"]
losses = trade_df[trade_df["Result"] == "❌ LOSS"]

win_rate = (len(wins) / total_trades * 100) if total_trades > 0 else 0
total_return = ((capital - STARTING_CAPITAL) / STARTING_CAPITAL) * 100
gross_profit = wins["P&L ($)"].sum() if len(wins) > 0 else 0
gross_loss   = abs(losses["P&L ($)"].sum()) if len(losses) > 0 else 0
profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else float("inf")

eq_series = pd.Series(equity_curve)
rolling_max = eq_series.cummax()
drawdowns = (eq_series - rolling_max) / rolling_max * 100
max_drawdown = abs(drawdowns.min())

print("\n" + "=" * 65)
print("     🌐 COMBINED FOREX PORTFOLIO PERFORMANCE (4 PAIRS)")
print("=" * 65)
print(f"  Starting Portfolio Capital : ${STARTING_CAPITAL:,.2f}")
print(f"  Final Portfolio Capital    : ${capital:,.2f}")
print(f"  Combined Net Return        : {total_return:+.2f}%")
print(f"  Total Portfolio Trades     : {total_trades}")
print(f"  Wins / Losses              : {len(wins)} Wins | {len(losses)} Losses")
print(f"  Portfolio Win Rate         : {win_rate:.1f}%")
print(f"  Portfolio Profit Factor    : {profit_factor:.2f}")
print(f"  Portfolio Max Drawdown     : {max_drawdown:.2f}%")
print("=" * 65)

# Breakdown by Pair
print("\n📊 Breakdown By Currency Pair:")
pair_summary = []
for p in PAIRS:
    p_trades = trade_df[trade_df["Pair"] == p]
    if len(p_trades) > 0:
        p_wins = p_trades[p_trades["Result"] == "✅ WIN"]
        p_wr = len(p_wins) / len(p_trades) * 100
        p_pnl = p_trades["P&L ($)"].sum()
        pair_summary.append({
            "Pair": p, "Trades": len(p_trades), "Win Rate": f"{p_wr:.1f}%",
            "Total P&L ($)": round(p_pnl, 2)
        })
    else:
        pair_summary.append({"Pair": p, "Trades": 0, "Win Rate": "0%", "Total P&L ($)": 0.0})

print(pd.DataFrame(pair_summary).to_string(index=False))

# ----------------------------------------------------------
# STEP 5: Plot Portfolio Equity & Drawdown
# ----------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), gridspec_kw={'height_ratios': [2.5, 1]})

ax1.plot(equity_dates, equity_curve, color="#059669", linewidth=2.2, label="Multi-Pair Portfolio Equity ($)")
ax1.axhline(STARTING_CAPITAL, color="gray", linestyle="--", alpha=0.7, label="Initial $10k")
ax1.fill_between(equity_dates, STARTING_CAPITAL, equity_curve,
                 where=[e >= STARTING_CAPITAL for e in equity_curve],
                 alpha=0.15, color="green")
ax1.fill_between(equity_dates, STARTING_CAPITAL, equity_curve,
                 where=[e < STARTING_CAPITAL for e in equity_curve],
                 alpha=0.15, color="red")
ax1.set_title("Multi-Pair Forex Portfolio (EURUSD, GBPUSD, USDJPY, AUDUSD)\n"
              f"Net Return: {total_return:+.2f}%  |  Profit Factor: {profit_factor:.2f}  |  Max DD: {max_drawdown:.2f}%",
              fontsize=13, fontweight='bold')
ax1.set_ylabel("Portfolio Balance (USD)")
ax1.legend(loc="upper left")
ax1.grid(alpha=0.3)

ax2.plot(equity_dates, drawdowns, color="#dc2626", linewidth=1.5, label="Portfolio Drawdown (%)")
ax2.fill_between(equity_dates, 0, drawdowns, color="#dc2626", alpha=0.2)
ax2.set_ylabel("Drawdown %")
ax2.set_xlabel("Date")
ax2.grid(alpha=0.3)
ax2.legend(loc="lower left")

for ax in (ax1, ax2):
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

plt.tight_layout()
chart_file = "results/portfolio_backtest.png"
plt.savefig(chart_file, dpi=150)
plt.close()

trade_df.to_csv("results/portfolio_trade_log.csv", index=False)
print(f"\n💾 Trade log saved to: results/portfolio_trade_log.csv")
print(f"📈 Portfolio chart saved to: {chart_file}")
