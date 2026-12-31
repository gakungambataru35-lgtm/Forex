# ============================================================
#  SCRIPT 9: Live Multi-Pair Dual-Regime Engine (MT5 Demo Ready)
#  forex_bot / 09_live_paper_trader.py
#
#  FEATURES:
#    1. Shared Dual-Regime Strategy (from strategy.py):
#       • TREND ENGINE (ADX >= 22): EMA 9/21 + 200 EMA + RSI
#       • MEAN-REVERSION (ADX < 20): Bollinger Bands + RSI bounce
#    2. Multi-Pair Scanning (4H Candles):
#       • EUR/USD, GBP/USD, AUD/USD (USD/JPY removed after Script 16/17)
#       • Isolated try/except per pair with alert on failure
#    3. Risk Controls:
#       • Daily Loss Limit circuit breaker (2.0% of start-of-day balance)
#       • Max Open Positions cap (2 concurrent positions max)
#       • 10-Minute Fresh-Bar Gate (only act if new 4H bar opened <= 10m ago)
#    4. MT5 Closed-Trade Sync:
#       • Polls MT5 deal history so SL/TP closes log exact
#         broker P&L to ledger and trigger Win/Loss alerts.
#
#  MODES:
#    python 09_live_paper_trader.py               # Single Yahoo 3-pair check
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
import MetaTrader5 as mt5

from strategy import (
    TREND_ADX_MIN,
    MR_ADX_MAX,
    resample_to_4h,
    add_indicators,
    evaluate_dual_regime_signal,
)

notifier_mod = importlib.import_module("11_notifier")
mt5_mod      = importlib.import_module("12_mt5_bridge")

# ----------------------------------------------------------
# CONFIGURATION
# ----------------------------------------------------------
USE_MT5          = False       # Set True (or pass --mt5) when MT5 terminal is open
PAIRS = [
    {"name": "EUR/USD", "mt5": "EURUSD", "yahoo": "EURUSD=X", "min_sl": 0.0008, "digits": 5, "is_jpy": False},
    {"name": "GBP/USD", "mt5": "GBPUSD", "yahoo": "GBPUSD=X", "min_sl": 0.0008, "digits": 5, "is_jpy": False},
    {"name": "AUD/USD", "mt5": "AUDUSD", "yahoo": "AUDUSD=X", "min_sl": 0.0008, "digits": 5, "is_jpy": False},
    # USD/JPY excluded based on Script 16/17 (4H PF 0.90; 3-pair basket raised OOS PF to 1.40)
]

RISK_PERCENT            = 0.0075   # 0.75% account risk per trade
STARTING_BALANCE        = 10_000.0
POLL_SECONDS            = 300      # Check every 5 minutes in --loop mode
MAX_OPEN_POSITIONS      = 2        # Max concurrent open positions across all pairs
DAILY_LOSS_LIMIT_PCT    = 0.02     # Stop new entries if daily loss reaches 2.0%
NEW_BAR_MAX_AGE_MINUTES = 10.0     # Only act if new 4H bar opened within last 10 min
MAX_SPREAD_PIPS         = 3.0      # Block MT5 entry if spread exceeds 3.0 pips

LEDGER_FILE      = "results/live_paper_ledger.csv"
SYNC_STATE_FILE  = "results/mt5_sync_state.json"
PAPER_STATE_FILE = "results/paper_state.json"
LEDGER_COLUMNS  = [
    "Timestamp", "Mode", "Action", "Symbol", "Side", "Price",
    "SL", "TP", "Units", "PnL ($)", "Balance ($)"
]
os.makedirs("results", exist_ok=True)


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


def is_new_4h_bar_fresh(bar_open_time, now_time=None, max_age_minutes=NEW_BAR_MAX_AGE_MINUTES):
    """
    Return (is_fresh, age_minutes) verifying the new 4H bar opened within max_age_minutes.
    Matches timezone awareness of bar_open_time (UTC for Yahoo, naive server time for MT5).
    """
    bar_ts = pd.Timestamp(bar_open_time)
    if now_time is None:
        if bar_ts.tzinfo is not None:
            now_ts = pd.Timestamp.now(tz=bar_ts.tzinfo)
        else:
            now_ts = pd.Timestamp.now()
    else:
        now_ts = pd.Timestamp(now_time)
        if bar_ts.tzinfo is not None and now_ts.tzinfo is None:
            now_ts = now_ts.tz_localize(bar_ts.tzinfo)
        elif bar_ts.tzinfo is None and now_ts.tzinfo is not None:
            now_ts = now_ts.tz_localize(None)

    age_minutes = (now_ts - bar_ts).total_seconds() / 60.0
    is_fresh = (-0.5 <= age_minutes <= max_age_minutes)
    return is_fresh, age_minutes


class LiveMultiPairBot:
    def __init__(self, use_mt5=USE_MT5, balance=STARTING_BALANCE):
        self.use_mt5 = use_mt5
        self.balance = balance
        self.positions = {p["name"]: None for p in PAIRS}
        self.last_prices = {}
        self.last_evaluated_bar = {p["name"]: None for p in PAIRS}
        self.notifier = notifier_mod.NotificationDispatcher()
        self.bridge = mt5_mod.MT5BrokerConnector() if use_mt5 else None

        self.daily_date = datetime.datetime.now(datetime.timezone.utc).date()
        self.daily_start_balance = self.balance
        self.daily_start_equity = self.balance
        self.daily_realized_pnl = 0.0
        self.daily_limit_alerted = False
        self._mt5_day_state_ready = False

        self._init_ledger()
        self._load_sync_state()

        if self.use_mt5:
            if not self.bridge.initialize():
                print("⚠️ MT5 terminal not running — falling back to Yahoo Finance 3-pair paper mode.")
                self.use_mt5 = False
            else:
                live_bal = self.bridge.get_account_balance()
                live_eq  = self.bridge.get_account_equity()
                if live_bal is not None:
                    self.balance = live_bal
                server_date = (
                    self.bridge.get_server_date([p["mt5"] for p in PAIRS])
                    or datetime.datetime.now(datetime.timezone.utc).date()
                )
                if (
                    self._sync_mt5_server_date == server_date.isoformat()
                    and self._sync_mt5_day_start_equity is not None
                ):
                    self.daily_date = server_date
                    self.daily_start_balance = float(self._sync_mt5_day_start_equity)
                    self.daily_start_equity  = float(self._sync_mt5_day_start_equity)
                    self.daily_limit_alerted = bool(self._sync_mt5_daily_limit_alerted)
                    self._mt5_day_state_ready = True
                else:
                    start_eq = float(live_eq) if live_eq is not None else float(self.balance)
                    self.daily_date = server_date
                    self.daily_start_balance = start_eq
                    self.daily_start_equity  = start_eq
                    self.daily_limit_alerted = False
                    self._mt5_day_state_ready = True
                    self._save_sync_state()

        if not self.use_mt5:
            self._seed_daily_pnl_from_ledger()
            self._load_paper_state()
            self.daily_start_equity = self.daily_start_balance
        else:
            self.sync_mt5_closed_deals()

    def _init_ledger(self):
        if not os.path.exists(LEDGER_FILE):
            pd.DataFrame(columns=LEDGER_COLUMNS).to_csv(LEDGER_FILE, index=False)
            return
        try:
            existing = pd.read_csv(LEDGER_FILE)
            if list(existing.columns) != LEDGER_COLUMNS:
                if len(existing) == 0:
                    pd.DataFrame(columns=LEDGER_COLUMNS).to_csv(LEDGER_FILE, index=False)
                else:
                    if "Mode" not in existing.columns:
                        existing["Mode"] = "LEGACY"
                    existing = existing.reindex(columns=LEDGER_COLUMNS)
                    existing.to_csv(LEDGER_FILE, index=False)
        except Exception:
            pd.DataFrame(columns=LEDGER_COLUMNS).to_csv(LEDGER_FILE, index=False)

    def _seed_daily_pnl_from_ledger(self):
        """Seed today's realized P&L from the CSV ledger so restarts preserve the daily limit."""
        if not os.path.exists(LEDGER_FILE):
            return
        try:
            df = pd.read_csv(LEDGER_FILE)
            if df.empty or "Timestamp" not in df.columns or "PnL ($)" not in df.columns:
                return
            today_str = self.daily_date.isoformat()
            ts_dates = df["Timestamp"].astype(str).str.slice(0, 10)
            today_closes = df[(ts_dates == today_str) & df["Action"].astype(str).str.startswith("CLOSE")]
            if not today_closes.empty:
                self.daily_realized_pnl = float(pd.to_numeric(today_closes["PnL ($)"], errors="coerce").fillna(0.0).sum())
        except Exception:
            pass

    def _sync_daily_risk_window(self):
        """Reset daily P&L tracking at MT5 server midnight (MT5) or UTC midnight (paper)."""
        if self.use_mt5:
            server_date = self.bridge.get_server_date([p["mt5"] for p in PAIRS])
            if server_date is not None and server_date != self.daily_date:
                live_eq = self.bridge.get_account_equity()
                start_eq = float(live_eq) if live_eq is not None else float(self.balance)
                self.daily_date = server_date
                self.daily_start_balance = start_eq
                self.daily_start_equity  = start_eq
                self.daily_realized_pnl  = 0.0
                self.daily_limit_alerted = False
                self._save_sync_state()
            return

        today = datetime.datetime.now(datetime.timezone.utc).date()
        if today != self.daily_date:
            self.daily_date = today
            self.daily_start_balance = self.balance
            self.daily_start_equity  = self.balance
            self.daily_realized_pnl  = 0.0
            self.daily_limit_alerted = False
            self._save_paper_state()

    def _load_paper_state(self):
        """Restore persisted Yahoo paper balance, open positions, and daily state across restarts."""
        if not os.path.exists(PAPER_STATE_FILE):
            self._save_paper_state()
            return
        try:
            with open(PAPER_STATE_FILE, "r", encoding="utf-8") as fh:
                state = json.load(fh)
            self.balance = float(state.get("balance", self.balance))
            saved_pos = state.get("positions", {})
            for pcfg in PAIRS:
                name = pcfg["name"]
                if name in saved_pos:
                    self.positions[name] = saved_pos[name]
            saved_bars = state.get("last_evaluated_bar", {})
            for pcfg in PAIRS:
                name = pcfg["name"]
                val = saved_bars.get(name)
                self.last_evaluated_bar[name] = pd.Timestamp(val) if val else None

            if state.get("daily_date") == self.daily_date.isoformat():
                self.daily_start_balance = float(state.get("daily_start_balance", self.balance))
                self.daily_realized_pnl  = float(state.get("daily_realized_pnl", self.daily_realized_pnl))
                self.daily_limit_alerted = bool(state.get("daily_limit_alerted", False))
            else:
                self.daily_start_balance = self.balance
                self.daily_realized_pnl = 0.0
                self.daily_limit_alerted = False
                self._save_paper_state()
        except Exception:
            self._save_paper_state()

    def _save_paper_state(self):
        """Persist Yahoo paper balance, open positions, and daily state."""
        if self.use_mt5:
            return
        state = {
            "balance": round(float(self.balance), 2),
            "positions": self.positions,
            "daily_date": self.daily_date.isoformat(),
            "daily_start_balance": round(float(self.daily_start_balance), 2),
            "daily_realized_pnl": round(float(self.daily_realized_pnl), 2),
            "daily_limit_alerted": bool(self.daily_limit_alerted),
            "last_evaluated_bar": {
                k: (v.isoformat() if v is not None else None)
                for k, v in self.last_evaluated_bar.items()
            },
        }
        with open(PAPER_STATE_FILE, "w", encoding="utf-8") as fh:
            json.dump(state, fh, indent=2)

    def _get_open_position_count(self):
        """Return total open positions across the portfolio."""
        if self.use_mt5:
            return self.bridge.count_open_positions()
        return sum(1 for pos in self.positions.values() if pos is not None)

    def _get_total_daily_pnl(self):
        """
        Return daily P&L in USD.
        In MT5 mode: realized P&L from bot closing deals since start of MT5 server day
                     plus floating P&L of open bot positions.
        In Yahoo paper mode: realized daily P&L + floating open paper P&L.
        """
        if self.use_mt5:
            return float(self.daily_realized_pnl) + float(self.bridge.get_total_unrealized_pnl())

        unrealized = 0.0
        for pair_cfg in PAIRS:
            name = pair_cfg["name"]
            pos = self.positions.get(name)
            if pos is not None and name in self.last_prices:
                unrealized += calc_pnl_usd(
                    pos["side"], pos["entry"], self.last_prices[name], pos["units"], pair_cfg["is_jpy"]
                )
        return self.daily_realized_pnl + unrealized

    def _is_daily_loss_limit_hit(self):
        """Check whether daily loss limit has been breached; alert once per server/UTC day."""
        self._sync_daily_risk_window()
        start_ref = self.daily_start_equity if self.use_mt5 else self.daily_start_balance
        limit_usd = start_ref * DAILY_LOSS_LIMIT_PCT
        daily_pnl = self._get_total_daily_pnl()
        if daily_pnl <= -limit_usd:
            if not self.daily_limit_alerted:
                self.daily_limit_alerted = True
                if self.use_mt5:
                    self._save_sync_state()
                else:
                    self._save_paper_state()
                day_label = "MT5 server day" if self.use_mt5 else "UTC day"
                self.notifier.dispatch_error_alert(
                    symbol="PORTFOLIO",
                    error_msg=(
                        f"Daily loss limit reached (${daily_pnl:+,.2f} <= -${limit_usd:,.2f}). "
                        f"New entries paused until next {day_label}."
                    ),
                    context="Daily Loss Circuit Breaker",
                )
            return True
        return False

    def _load_sync_state(self):
        self._sync_mt5_server_date = None
        self._sync_mt5_day_start_equity = None
        self._sync_mt5_daily_limit_alerted = False
        if os.path.exists(SYNC_STATE_FILE):
            with open(SYNC_STATE_FILE, "r", encoding="utf-8") as fh:
                state = json.load(fh)
            self.last_deal_sync = datetime.datetime.fromisoformat(state["last_deal_sync"])
            self.seen_deal_tickets = {int(t) for t in state.get("seen_tickets", [])}
            self._sync_mt5_server_date = state.get("mt5_server_date")
            raw_eq = state.get("mt5_day_start_equity")
            self._sync_mt5_day_start_equity = float(raw_eq) if raw_eq is not None else None
            self._sync_mt5_daily_limit_alerted = bool(state.get("mt5_daily_limit_alerted", False))
        else:
            self.last_deal_sync = datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None) - datetime.timedelta(minutes=5)
            self.seen_deal_tickets = set()
            self._save_sync_state()

    def _save_sync_state(self):
        if self.use_mt5 and self._mt5_day_state_ready:
            self._sync_mt5_server_date = self.daily_date.isoformat()
            self._sync_mt5_day_start_equity = round(float(self.daily_start_equity), 2)
            self._sync_mt5_daily_limit_alerted = bool(self.daily_limit_alerted)

        state = {
            "last_deal_sync": self.last_deal_sync.isoformat(),
            "seen_tickets": sorted(self.seen_deal_tickets)[-1000:],
            "mt5_server_date": self._sync_mt5_server_date,
            "mt5_day_start_equity": self._sync_mt5_day_start_equity,
            "mt5_daily_limit_alerted": self._sync_mt5_daily_limit_alerted,
        }
        with open(SYNC_STATE_FILE, "w", encoding="utf-8") as fh:
            json.dump(state, fh, indent=2)

    def log_event(self, engine, action, symbol, side, price, sl, tp, units, pnl=0.0, digits=5):
        base_mode = "MT5_DEMO" if self.use_mt5 else "YAHOO_PAPER"
        now_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        entry = {
            "Timestamp": now_utc,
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

    @staticmethod
    def _close_action_from_deal(deal):
        """Map deal close reason (SL, TP, or manual) to a ledger/alert action label."""
        reason = deal.get("reason")
        if reason == "TP":
            return "CLOSE_TAKE_PROFIT"
        if reason == "SL":
            return "CLOSE_STOP_LOSS"
        if reason == "manual":
            return "CLOSE_MANUAL"
        return "CLOSE_TAKE_PROFIT" if deal["pnl"] >= 0 else "CLOSE_STOP_LOSS"

    def sync_mt5_closed_deals(self):
        """Detect SL/TP/manual closes on MT5 server, recompute daily realized P&L, log & alert."""
        if not self.use_mt5:
            return
        live_bal = self.bridge.get_account_balance()
        if live_bal is not None:
            self.balance = live_bal

        deals = self.bridge.get_closed_deals()
        # Realized P&L from all bot closing deals since the start of the current MT5 server day
        self.daily_realized_pnl = sum(
            float(d["pnl"]) for d in deals if d["time"].date() == self.daily_date
        )

        new_deals = sorted(
            [d for d in deals if d["ticket"] not in self.seen_deal_tickets],
            key=lambda d: (d["time"], d["ticket"]),
        )
        if not new_deals:
            return

        for d in new_deals:
            action = self._close_action_from_deal(d)
            digits = 3 if "JPY" in d["symbol"] else 5
            self.log_event("MT5_CLOSE", action, d["symbol"], d["side"], d["price"], 0.0, 0.0, d["units"], d["pnl"], digits=digits)
            self.seen_deal_tickets.add(d["ticket"])
            if d["time"] > self.last_deal_sync:
                self.last_deal_sync = d["time"]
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
        df_4h = resample_to_4h(raw)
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
            self.daily_realized_pnl += pnl
            action = "CLOSE_TAKE_PROFIT" if hit_tp else "CLOSE_STOP_LOSS"
            self.log_event(pos["engine"], action, name, side, exit_p, 0.0, 0.0, units, pnl, digits=pair_cfg["digits"])
            self.positions[name] = None
            self._save_paper_state()
        else:
            float_pnl = calc_pnl_usd(side, entry, current_price, units, pair_cfg["is_jpy"])
            print(f"      📌 Holding {side} [{pos['engine']}]: Float ${float_pnl:+.2f}")

    def evaluate_pair(self, pair_cfg):
        """Scan one currency pair's closed 4H bar and execute if flat, fresh, within limits & signaled."""
        name = pair_cfg["name"]
        digits = pair_cfg["digits"]
        df = self.fetch_4h_data(pair_cfg)
        if df is None or len(df) < 3:
            raise RuntimeError(f"Insufficient 4H data returned for {name}")

        live_price   = float(df.iloc[-1]["Close"])
        new_bar_time = df.index[-1]
        closed       = df.iloc[-2]
        prev_closed  = df.iloc[-3]
        bar_time     = df.index[-2]

        self.last_prices[name] = live_price
        self._manage_yahoo_position(pair_cfg, live_price)

        is_flat = (not self.bridge.has_open_position(pair_cfg["mt5"])) if self.use_mt5 else (self.positions[name] is None)
        if not is_flat:
            print(f"   • {name:7} | Price {live_price:.{digits}f} | 📌 Open position active")
            return

        # Requirement (4): Only act on a signal if the new 4H bar opened within the last 10 minutes
        ref_now = self.bridge.get_symbol_tick_time(pair_cfg["mt5"]) if self.use_mt5 else None
        is_fresh, age_minutes = is_new_4h_bar_fresh(new_bar_time, now_time=ref_now)
        if not is_fresh:
            print(
                f"   • {name:7} | Price {live_price:.{digits}f} | "
                f"⏳ New 4H bar opened {age_minutes:.1f}m ago (> {NEW_BAR_MAX_AGE_MINUTES:.0f}m window) — skipping entry"
            )
            return

        if self.last_evaluated_bar[name] == bar_time:
            print(f"   • {name:7} | Price {live_price:.{digits}f} | ⏳ Bar {bar_time.strftime('%m-%d %H:%M')} already checked")
            return
        self.last_evaluated_bar[name] = bar_time

        # Requirement (3a): Daily loss limit circuit breaker
        if self._is_daily_loss_limit_hit():
            print(f"   • {name:7} | Price {live_price:.{digits}f} | 🛑 Daily loss limit hit — new entries paused")
            return

        # Requirement (3b): Max open positions cap
        open_count = self._get_open_position_count()
        if open_count >= MAX_OPEN_POSITIONS:
            print(f"   • {name:7} | Price {live_price:.{digits}f} | 🛑 Max open positions ({open_count}/{MAX_OPEN_POSITIONS}) reached — skipping entry")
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
            res = self.bridge.place_market_order(
                pair_cfg["mt5"], order_type, lots, sl, tp,
                comment=f"ForexBot_{engine}", max_spread_pips=MAX_SPREAD_PIPS
            )
            if res is not None:
                self.log_event(engine, f"OPEN_{side}", pair_cfg["mt5"], side, res.price, sl, tp, round(float(res.volume) * 100_000), digits=digits)
        else:
            self.positions[name] = {"engine": engine, "side": side, "entry": live_price, "sl": sl, "tp": tp, "units": units}
            self.log_event(engine, f"OPEN_{side}", name, side, live_price, sl, tp, units, digits=digits)
            self._save_paper_state()

    def evaluate_all_pairs(self):
        """Sync closed MT5 deals, then scan all active currency pairs with isolated error handling."""
        self._sync_daily_risk_window()
        self.sync_mt5_closed_deals()

        open_count = self._get_open_position_count()
        daily_pnl  = self._get_total_daily_pnl()
        start_ref  = self.daily_start_equity if self.use_mt5 else self.daily_start_balance
        limit_usd  = start_ref * DAILY_LOSS_LIMIT_PCT
        print(
            f"\n⏰ {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | "
            f"Scanning {len(PAIRS)} pairs (Balance: ${self.balance:,.2f} | Open: {open_count}/{MAX_OPEN_POSITIONS} | "
            f"Daily P&L: ${daily_pnl:+,.2f} / Limit: -${limit_usd:,.2f})"
        )

        # Requirement (2): Isolate each pair in try/except and send alert on failure
        for pair_cfg in PAIRS:
            try:
                self.evaluate_pair(pair_cfg)
            except Exception as exc:
                err_msg = f"{type(exc).__name__}: {exc}"
                print(f"   • {pair_cfg['name']:7} | ❌ ERROR: {err_msg}")
                self.notifier.dispatch_error_alert(
                    symbol=pair_cfg["name"],
                    error_msg=err_msg,
                    context="Live 4H pair evaluation",
                )


if __name__ == "__main__":
    use_mt5_flag = USE_MT5 or ("--mt5" in sys.argv)
    loop_flag    = "--loop" in sys.argv

    pair_banner = ", ".join(p["mt5"] for p in PAIRS)
    print("=" * 78)
    print(f"   🚀 MULTI-PAIR DUAL-REGIME LIVE ENGINE ({pair_banner})")
    print("=" * 78)

    bot = LiveMultiPairBot(use_mt5=use_mt5_flag, balance=STARTING_BALANCE)
    mode_label = "MetaTrader 5 Demo Terminal" if bot.use_mt5 else "Yahoo Finance 4H Paper Simulation"
    print(f"  Active Mode    : {mode_label}")
    print(f"  Account Equity : ${bot.balance:,.2f}")
    print(f"  Engines        : Trend (ADX >= {TREND_ADX_MIN:.0f}) + Mean-Reversion (ADX < {MR_ADX_MAX:.0f})")
    print(f"  Risk Controls  : {RISK_PERCENT*100:.2f}%/trade | Max Open: {MAX_OPEN_POSITIONS} | Daily Loss Cap: {DAILY_LOSS_LIMIT_PCT*100:.1f}%")
    print(f"  Entry Window   : New 4H bar age <= {NEW_BAR_MAX_AGE_MINUTES:.0f} min")
    print("=" * 78)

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
