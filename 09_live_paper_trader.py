# ============================================================
#  SCRIPT 9: Live Multi-Pair Dual-Regime Engine (MT5 Demo Ready)
#  forex_bot / 09_live_paper_trader.py
#
#  FEATURES:
#    1. Multi-Pair Scanning (4H Candles):
#       • EUR/USD, GBP/USD, USD/JPY, AUD/USD
#    2. Dual-Regime Strategy:
#       • TREND ENGINE (ADX >= 22): EMA 9/21 + 200 EMA + RSI
#       • MEAN-REVERSION (ADX < 20): Bollinger Bands + RSI bounce
#    3. MT5 Closed-Trade Sync:
#       • Polls MT5 deal history so SL/TP closes log exact
#         broker P&L to ledger and trigger Win/Loss alerts.
#
#  MODES:
#    python 09_live_paper_trader.py               # Single Yahoo 4-pair check
#    python 09_live_paper_trader.py --mt5         # Single MT5 Demo check
#    python 09_live_paper_trader.py --mt5 --loop  # Continuous 5m MT5 loop
# ============================================================

import os
import sys
import json
import time
import datetime
import importlib
import pandas as pd
import yfinance as yf
import ta
import MetaTrader5 as mt5

notifier_mod = importlib.import_module("11_notifier")
mt5_mod      = importlib.import_module("12_mt5_bridge")

# ----------------------------------------------------------
# CONFIGURATION
# ----------------------------------------------------------
USE_MT5          = False       # Set True (or pass --mt5) when MT5 terminal is open
PAIRS = [
    {"name": "EUR/USD", "mt5": "EURUSD", "yahoo": "EURUSD=X", "min_sl": 0.0008, "digits": 5, "is_jpy": False},
    {"name": "GBP/USD", "mt5": "GBPUSD", "yahoo": "GBPUSD=X", "min_sl": 0.0008, "digits": 5, "is_jpy": False},
    {"name": "USD/JPY", "mt5": "USDJPY", "yahoo": "USDJPY=X", "min_sl": 0.0800, "digits": 3, "is_jpy": True},
    {"name": "AUD/USD", "mt5": "AUDUSD", "yahoo": "AUDUSD=X", "min_sl": 0.0008, "digits": 5, "is_jpy": False},
]

FAST_EMA         = 9
SLOW_EMA         = 21
TREND_EMA        = 200
TREND_ADX_MIN    = 22.0
MR_ADX_MAX       = 20.0
RISK_PERCENT     = 0.0075      # 0.75% account risk per trade
STARTING_BALANCE = 10_000.0
POLL_SECONDS     = 300         # Check every 5 minutes in --loop mode

LEDGER_FILE     = "results/live_paper_ledger.csv"
SYNC_STATE_FILE = "results/mt5_sync_state.json"
os.makedirs("results", exist_ok=True)


def add_indicators(df):
    """Add EMAs, RSI, ATR, ADX, and Bollinger Bands to a 4-Hour OHLC dataframe."""
    close = df["Close"].astype(float)
    high  = df["High"].astype(float)
    low   = df["Low"].astype(float)

    df["Fast"]  = ta.trend.ema_indicator(close, window=FAST_EMA)
    df["Slow"]  = ta.trend.ema_indicator(close, window=SLOW_EMA)
    df["Trend"] = ta.trend.ema_indicator(close, window=TREND_EMA)
    df["RSI"]   = ta.momentum.rsi(close, window=14)
    df["ATR"]   = ta.volatility.average_true_range(high, low, close, window=14)
    df["ADX"]   = ta.trend.adx(high, low, close, window=14)

    bb = ta.volatility.BollingerBands(close, window=20, window_dev=2.0)
    df["BB_High"] = bb.bollinger_hband()
    df["BB_Mid"]  = bb.bollinger_mavg()
    df["BB_Low"]  = bb.bollinger_lband()
    return df.dropna().copy()


def evaluate_dual_regime_signal(prev_bar, closed_bar, live_price, min_sl_dist):
    """
    Evaluate Trend (ADX >= 22) and Mean-Reversion (ADX < 20) rules on closed 4H bar.
    Returns (engine, side, sl, tp, status_note).
    """
    adx = float(closed_bar["ADX"])
    rsi = float(closed_bar["RSI"])
    atr = float(closed_bar["ATR"])
    close_p = float(closed_bar["Close"])

    # --- Engine 1: Trend Following (ADX >= 22) ---
    if adx >= TREND_ADX_MIN:
        cross_up   = (prev_bar["Fast"] <= prev_bar["Slow"]) and (closed_bar["Fast"] > closed_bar["Slow"])
        cross_down = (prev_bar["Fast"] >= prev_bar["Slow"]) and (closed_bar["Fast"] < closed_bar["Slow"])
        sl_dist = max(atr * 1.2, min_sl_dist)
        tp_dist = sl_dist * (2.8 / 1.2)

        if cross_up and (close_p > float(closed_bar["Trend"])) and (rsi < 68):
            return "TREND", "LONG", live_price - sl_dist, live_price + tp_dist, "TREND BUY signal"
        if cross_down and (close_p < float(closed_bar["Trend"])) and (rsi > 32):
            return "TREND", "SHORT", live_price + sl_dist, live_price - tp_dist, "TREND SELL signal"
        return None, None, None, None, f"TREND (ADX {adx:.1f}) — no crossover"

    # --- Engine 2: Mean Reversion (ADX < 20) ---
    if adx < MR_ADX_MAX:
        sl_dist = max(atr * 1.5, min_sl_dist)
        tp_dist = max(abs(float(closed_bar["BB_Mid"]) - live_price), sl_dist * 1.1)

        if (close_p <= float(closed_bar["BB_Low"])) and (rsi < 32):
            return "MEAN_REV", "LONG", live_price - sl_dist, live_price + tp_dist, "MEAN-REV oversold BUY"
        if (close_p >= float(closed_bar["BB_High"])) and (rsi > 68):
            return "MEAN_REV", "SHORT", live_price + sl_dist, live_price - tp_dist, "MEAN-REV overbought SELL"
        return None, None, None, None, f"RANGING (ADX {adx:.1f}) — inside BB"

    return None, None, None, None, f"NEUTRAL (ADX {adx:.1f}) — waiting"


def calc_position_units(balance, risk_pct, sl_dist, price, is_jpy):
    """Size position in base units so SL loss equals risk_pct of USD balance."""
    risk_dollars = balance * risk_pct
    if is_jpy:
        return max(round((risk_dollars * price) / sl_dist), 1)
    return max(round(risk_dollars / sl_dist), 1)


def calc_pnl_usd(side, entry_p, exit_p, units, is_jpy):
    """Convert raw price move to USD profit/loss for JPY and non-JPY pairs."""
    diff = (exit_p - entry_p) if side == "LONG" else (entry_p - exit_p)
    return ((diff * units) / exit_p) if is_jpy else (diff * units)


class LiveMultiPairBot:
    def __init__(self, use_mt5=USE_MT5, balance=STARTING_BALANCE):
        self.use_mt5 = use_mt5
        self.balance = balance
        self.positions = {p["name"]: None for p in PAIRS}
        self.last_evaluated_bar = {p["name"]: None for p in PAIRS}
        self.notifier = notifier_mod.NotificationDispatcher()
        self.bridge = mt5_mod.MT5BrokerConnector() if use_mt5 else None
        self._init_ledger()
        self._load_sync_state()

        if self.use_mt5:
            if not self.bridge.initialize():
                print("⚠️ MT5 terminal not running — falling back to Yahoo Finance 4-pair paper mode.")
                self.use_mt5 = False
            else:
                live_bal = self.bridge.get_account_balance()
                if live_bal is not None:
                    self.balance = live_bal

    def _init_ledger(self):
        if not os.path.exists(LEDGER_FILE):
            pd.DataFrame(columns=[
                "Timestamp", "Mode", "Action", "Symbol", "Side", "Price",
                "SL", "TP", "Units", "PnL ($)", "Balance ($)"
            ]).to_csv(LEDGER_FILE, index=False)

    def _load_sync_state(self):
        if os.path.exists(SYNC_STATE_FILE):
            with open(SYNC_STATE_FILE, "r", encoding="utf-8") as fh:
                state = json.load(fh)
            self.last_deal_sync = datetime.datetime.fromisoformat(state["last_deal_sync"])
            self.seen_deal_tickets = set(state.get("seen_tickets", []))
        else:
            # Start tracking new broker deals from right now
            self.last_deal_sync = datetime.datetime.now() - datetime.timedelta(minutes=5)
            self.seen_deal_tickets = set()
            self._save_sync_state()

    def _save_sync_state(self):
        state = {
            "last_deal_sync": self.last_deal_sync.isoformat(),
            "seen_tickets": sorted(list(self.seen_deal_tickets))[-500:],
        }
        with open(SYNC_STATE_FILE, "w", encoding="utf-8") as fh:
            json.dump(state, fh, indent=2)

    def log_event(self, engine, action, symbol, side, price, sl, tp, units, pnl=0.0, digits=5):
        base_mode = "MT5_DEMO" if self.use_mt5 else "YAHOO_PAPER"
        entry = {
            "Timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Mode": f"{base_mode}_{engine}",
            "Action": action,
            "Symbol": symbol,
            "Side": side,
            "Price": round(price, digits),
            "SL": round(sl, digits) if sl else 0.0,
            "TP": round(tp, digits) if tp else 0.0,
            "Units": units,
            "PnL ($)": round(pnl, 2),
            "Balance ($)": round(self.balance, 2),
        }
        pd.DataFrame([entry]).to_csv(LEDGER_FILE, mode="a", header=False, index=False)
        print(f"📝 [LEDGER] [{engine}] {symbol} {action} {side} @ {price:.{digits}f} | PnL: ${pnl:+.2f} | Balance: ${self.balance:,.2f}")
        self.notifier.dispatch_trade_alert(
            action_type=action, symbol=f"{symbol} [{engine}]", side=side,
            price=price, sl=sl, tp=tp, units=units, pnl=pnl, balance=self.balance
        )

    def sync_mt5_closed_deals(self):
        """Detect SL/TP closes on MT5 server, update ledger, and send Win/Loss phone alerts."""
        if not self.use_mt5:
            return
        live_bal = self.bridge.get_account_balance()
        if live_bal is not None:
            self.balance = live_bal

        deals = self.bridge.get_closed_deals(self.last_deal_sync)
        new_deals = [d for d in deals if d["ticket"] not in self.seen_deal_tickets]
        if not new_deals:
            return

        for d in new_deals:
            action = "CLOSE_TAKE_PROFIT" if d["pnl"] >= 0 else "CLOSE_STOP_LOSS"
            digits = 3 if "JPY" in d["symbol"] else 5
            self.log_event("MT5_CLOSE", action, d["symbol"], d["side"], d["price"], 0.0, 0.0, d["units"], d["pnl"], digits=digits)
            self.seen_deal_tickets.add(d["ticket"])
            if d["time"] > self.last_deal_sync:
                self.last_deal_sync = d["time"] - datetime.timedelta(seconds=5)
        self._save_sync_state()

    def fetch_4h_data(self, pair_cfg):
        """Fetch live 4H candles from MT5 or resample Yahoo 1H bars into 4H."""
        if self.use_mt5:
            df = self.bridge.fetch_live_candles(pair_cfg["mt5"], timeframe=mt5.TIMEFRAME_H4, count=300)
            return add_indicators(df) if df is not None else None

        raw = yf.download(pair_cfg["yahoo"], period="120d", interval="1h", progress=False)
        if raw is None or len(raw) == 0:
            return None
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        raw = raw.loc[:, ~raw.columns.duplicated()].copy()
        for col in ["Open", "High", "Low", "Close"]:
            raw[col] = raw[col].astype(float)
        df_4h = raw.resample("4h").agg({
            "Open": "first", "High": "max", "Low": "min", "Close": "last"
        }).dropna()
        return add_indicators(df_4h)

    def _manage_yahoo_position(self, pair_cfg, current_price):
        """Check SL/TP on simulated Yahoo paper positions."""
        name = pair_cfg["name"]
        pos = self.positions[name]
        if self.use_mt5 or pos is None:
            return

        side, entry, sl, tp, units = pos["side"], pos["entry"], pos["sl"], pos["tp"], pos["units"]
        hit_sl = (current_price <= sl) if side == "LONG" else (current_price >= sl)
        hit_tp = (current_price >= tp) if side == "LONG" else (current_price <= tp)

        if hit_sl or hit_tp:
            exit_p = sl if hit_sl else tp
            pnl = calc_pnl_usd(side, entry, exit_p, units, pair_cfg["is_jpy"])
            self.balance += pnl
            action = "CLOSE_TAKE_PROFIT" if hit_tp else "CLOSE_STOP_LOSS"
            self.log_event(pos["engine"], action, name, side, exit_p, 0.0, 0.0, units, pnl, digits=pair_cfg["digits"])
            self.positions[name] = None
        else:
            float_pnl = calc_pnl_usd(side, entry, current_price, units, pair_cfg["is_jpy"])
            print(f"      📌 Holding {side} [{pos['engine']}]: Float ${float_pnl:+.2f}")

    def evaluate_pair(self, pair_cfg):
        """Scan one currency pair's closed 4H bar and execute if flat & signaled."""
        name = pair_cfg["name"]
        digits = pair_cfg["digits"]
        df = self.fetch_4h_data(pair_cfg)
        if df is None or len(df) < 3:
            print(f"   • {name}: ⚠️ Insufficient 4H data")
            return

        live_price  = float(df.iloc[-1]["Close"])
        closed      = df.iloc[-2]
        prev_closed = df.iloc[-3]
        bar_time    = df.index[-2]

        self._manage_yahoo_position(pair_cfg, live_price)

        if self.last_evaluated_bar[name] == bar_time:
            print(f"   • {name:7} | Price {live_price:.{digits}f} | ⏳ Bar {bar_time.strftime('%m-%d %H:%M')} already checked")
            return
        self.last_evaluated_bar[name] = bar_time

        is_flat = (not self.bridge.has_open_position(pair_cfg["mt5"])) if self.use_mt5 else (self.positions[name] is None)
        if not is_flat:
            print(f"   • {name:7} | Price {live_price:.{digits}f} | 📌 Open position active")
            return

        engine, side, sl, tp, note = evaluate_dual_regime_signal(prev_closed, closed, live_price, pair_cfg["min_sl"])
        if side is None:
            print(f"   • {name:7} | Price {live_price:.{digits}f} | RSI {closed['RSI']:4.1f} | ADX {closed['ADX']:4.1f} → {note}")
            return

        sl_dist = abs(live_price - sl)
        units = calc_position_units(self.balance, RISK_PERCENT, sl_dist, live_price, pair_cfg["is_jpy"])
        lots  = max(round(units / 100_000, 2), 0.01)

        print(f"   • {name:7} | 🔥 {note} ({side}) @ {live_price:.{digits}f} | Lots: {lots:.2f}")

        if self.use_mt5:
            order_type = mt5.ORDER_TYPE_BUY if side == "LONG" else mt5.ORDER_TYPE_SELL
            res = self.bridge.place_market_order(pair_cfg["mt5"], order_type, lots, sl, tp, comment=f"ForexBot_{engine}")
            if res is not None:
                self.log_event(engine, f"OPEN_{side}", pair_cfg["mt5"], side, res.price, sl, tp, round(float(res.volume) * 100_000), digits=digits)
        else:
            self.positions[name] = {"engine": engine, "side": side, "entry": live_price, "sl": sl, "tp": tp, "units": units}
            self.log_event(engine, f"OPEN_{side}", name, side, live_price, sl, tp, units, digits=digits)

    def evaluate_all_pairs(self):
        """Sync closed MT5 deals, then scan all 4 currency pairs."""
        self.sync_mt5_closed_deals()
        print(f"\n⏰ {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Scanning 4 pairs (Balance: ${self.balance:,.2f})")
        for pair_cfg in PAIRS:
            self.evaluate_pair(pair_cfg)


if __name__ == "__main__":
    use_mt5_flag = USE_MT5 or ("--mt5" in sys.argv)
    loop_flag    = "--loop" in sys.argv

    print("=" * 74)
    print("   🚀 MULTI-PAIR DUAL-REGIME LIVE ENGINE (EURUSD, GBPUSD, USDJPY, AUDUSD)")
    print("=" * 74)

    bot = LiveMultiPairBot(use_mt5=use_mt5_flag, balance=STARTING_BALANCE)
    mode_label = "MetaTrader 5 Demo Terminal" if bot.use_mt5 else "Yahoo Finance 4H Paper Simulation"
    print(f"  Active Mode    : {mode_label}")
    print(f"  Account Equity : ${bot.balance:,.2f}")
    print(f"  Engines        : Trend (ADX >= {TREND_ADX_MIN:.0f}) + Mean-Reversion (ADX < {MR_ADX_MAX:.0f})")
    print(f"  Risk Profile   : {RISK_PERCENT*100:.2f}%/trade across 4 pairs")
    print("=" * 74)

    try:
        while True:
            bot.evaluate_all_pairs()
            if not loop_flag:
                break
            print(f"\n⏳ Sleeping {POLL_SECONDS // 60} min until next check (Ctrl+C to stop)...")
            time.sleep(POLL_SECONDS)
    except KeyboardInterrupt:
        print("\n🛑 Bot stopped by user.")
    finally:
        if bot.use_mt5 and bot.bridge is not None:
            bot.bridge.close()

    print(f"\n📁 Ledger file: {LEDGER_FILE}")
