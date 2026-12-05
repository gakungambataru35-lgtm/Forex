# ============================================================
#  SCRIPT 12: Production MetaTrader 5 (MT5) Broker Connector
#  forex_bot / 12_mt5_bridge.py
#
#  WHAT THIS SCRIPT DOES:
#    Links Python directly to the MetaTrader 5 desktop terminal:
#      1. Authenticates into broker demo/live account.
#      2. Streams institutional tick candles directly from broker.
#      3. Automatically sizes lots (Standard/Mini/Micro lots).
#      4. Places real market orders with SL & TP attached.
# ============================================================

import os
import sys
import datetime
import pandas as pd
import MetaTrader5 as mt5

class MT5BrokerConnector:
    def __init__(self, login=None, password=None, server=None):
        self.login = login
        self.password = password
        self.server = server
        self.connected = False

    def initialize(self):
        """Initializes connection to the MT5 desktop terminal."""
        print("🔌 Connecting to MetaTrader 5 terminal...")
        if not mt5.initialize():
            err = mt5.last_error()
            print(f"⚠️ MetaTrader 5 initialization failed: {err}")
            print("\n💡 SETUP INSTRUCTIONS TO CONNECT YOUR BROKER DEMO:")
            print("   1. Download MetaTrader 5 from any broker (Pepperstone, IC Markets, etc.)")
            print("   2. In MT5: File -> Open an Account -> Select Demo Server -> Register Demo")
            print("   3. Keep the MT5 terminal running on your computer.")
            print("   4. When MT5 is open, this script connects automatically with 0-latency!\n")
            self.connected = False
            return False

        # If credentials provided, login explicitly
        if self.login and self.password and self.server:
            authorized = mt5.login(self.login, password=self.password, server=self.server)
            if not authorized:
                print(f"❌ Failed to login to MT5 account {self.login}: {mt5.last_error()}")
                self.connected = False
                return False

        account = mt5.account_info()
        if account is not None:
            print("=" * 65)
            print("   ✅ CONNECTED TO METATRADER 5 TERMINAL SUCCESSFULLY")
            print("=" * 65)
            print(f"  Account Login    : {account.login}")
            print(f"  Broker Server    : {account.server}")
            print(f"  Currency         : {account.currency}")
            print(f"  Balance          : ${account.balance:,.2f}")
            print(f"  Equity           : ${account.equity:,.2f}")
            print(f"  Leverage         : 1:{account.leverage}")
            print("=" * 65)
            self.connected = True
            return True
        else:
            print("⚠️ MT5 initialized, but no active account is logged in.")
            self.connected = False
            return False

    def get_account_balance(self):
        """Return live MT5 account balance, or None if unavailable."""
        if not self.connected:
            return None
        info = mt5.account_info()
        return float(info.balance) if info is not None else None

    def has_open_position(self, symbol="EURUSD"):
        """Check if this bot already has an open MT5 position on symbol."""
        if not self.connected:
            return False
        positions = mt5.positions_get(symbol=symbol)
        return positions is not None and len(positions) > 0

    def get_closed_deals(self, since_dt, magic=100888):
        """Return closed MT5 deals for our bot's magic number since since_dt."""
        if not self.connected:
            return []
        until_dt = datetime.datetime.now() + datetime.timedelta(days=1)
        deals = mt5.history_deals_get(since_dt, until_dt)
        if deals is None:
            return []
        closed = []
        for d in deals:
            if d.magic == magic and d.entry == mt5.DEAL_ENTRY_OUT:
                closed.append({
                    "ticket": int(d.ticket),
                    "position_id": int(d.position_id),
                    "symbol": d.symbol,
                    "side": "LONG" if d.type == mt5.DEAL_TYPE_SELL else "SHORT",
                    "price": float(d.price),
                    "units": round(float(d.volume) * 100_000),
                    "pnl": float(d.profit) + float(d.swap) + float(d.commission),
                    "reason_code": int(d.reason),
                    "time": datetime.datetime.fromtimestamp(d.time),
                })
        return closed

    def fetch_live_candles(self, symbol="EURUSD", timeframe=mt5.TIMEFRAME_H1, count=250):
        """Fetches OHLCV candlestick data directly from MT5 broker server."""
        if not self.connected:
            raise ConnectionError("Not connected to MT5.")

        mt5.symbol_select(symbol, True)
        rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, count)
        if rates is None or len(rates) == 0:
            print(f"⚠️ Failed to copy rates for {symbol}: {mt5.last_error()}")
            return None

        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s")
        df = df.set_index("time")
        df = df.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "tick_volume": "Volume"})
        return df

    @staticmethod
    def _pick_filling_mode(sym_info):
        """Select supported broker filling mode from symbol bitmask."""
        mode = getattr(sym_info, "filling_mode", 0)
        if mode & 2:  # SYMBOL_FILLING_IOC
            return mt5.ORDER_FILLING_IOC
        if mode & 1:  # SYMBOL_FILLING_FOK
            return mt5.ORDER_FILLING_FOK
        return mt5.ORDER_FILLING_RETURN

    @staticmethod
    def _normalize_volume(lots, sym_info):
        """Snap requested lot size to broker volume_step, min, and max."""
        step = sym_info.volume_step or 0.01
        snapped = round(round(lots / step) * step, 2)
        return max(sym_info.volume_min, min(snapped, sym_info.volume_max))

    def place_market_order(self, symbol, order_type, lots, sl_price, tp_price, comment="ForexBot"):
        """
        Transmits a market execution order directly to broker order book.
        order_type: mt5.ORDER_TYPE_BUY or mt5.ORDER_TYPE_SELL
        """
        if not self.connected:
            raise ConnectionError("Not connected to MT5.")

        if not mt5.symbol_select(symbol, True):
            print(f"❌ Failed to select {symbol} in Market Watch.")
            return None

        sym_info = mt5.symbol_info(symbol)
        tick = mt5.symbol_info_tick(symbol)
        if sym_info is None or tick is None:
            print(f"❌ Could not retrieve symbol info/tick for {symbol}")
            return None

        digits = sym_info.digits
        price = tick.ask if order_type == mt5.ORDER_TYPE_BUY else tick.bid
        norm_lots = self._normalize_volume(float(lots), sym_info)
        norm_sl = round(float(sl_price), digits)
        norm_tp = round(float(tp_price), digits)

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": norm_lots,
            "type": order_type,
            "price": price,
            "sl": norm_sl,
            "tp": norm_tp,
            "deviation": 20,
            "magic": 100888,  # Unique Bot identifier
            "comment": comment,
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": self._pick_filling_mode(sym_info),
        }

        print(f"\n📡 Transmitting order: {'BUY' if order_type == mt5.ORDER_TYPE_BUY else 'SELL'} {norm_lots} lots {symbol} @ {price:.{digits}f} (SL: {norm_sl:.{digits}f}, TP: {norm_tp:.{digits}f})...")
        result = mt5.order_send(request)

        if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
            code = getattr(result, "retcode", None)
            msg = getattr(result, "comment", mt5.last_error())
            print(f"❌ Order failed: retcode={code} ({msg})")
            return None

        print(f"✅ Order executed successfully! Ticket #{result.order} | Fill Price: {result.price}")
        return result

    def close(self):
        """Disconnects cleanly from MT5."""
        mt5.shutdown()
        print("🔌 MT5 connection closed.")


def generate_mql_order_spec_preview():
    """Demonstrates exact institutional order payload formatting."""
    print("📋 [SPECIFICATION PREVIEW] Institutional MT5 Order Structure:")
    spec = {
        "action": "TRADE_ACTION_DEAL (Instant Execution)",
        "magic_number": 100888,
        "symbol": "EURUSD",
        "order_type": "ORDER_TYPE_BUY / ORDER_TYPE_SELL",
        "lots": "0.10 (10,000 units / 1 Mini Lot)",
        "stop_loss": "Exact price calculated by dynamic ATR",
        "take_profit": "Exact price calculated by dynamic ATR",
        "filling_policy": "ORDER_FILLING_IOC (Immediate Or Cancel)",
        "slippage_points": 20
    }
    for k, v in spec.items():
        print(f"   • {k:16}: {v}")


if __name__ == "__main__":
    print("=" * 65)
    print("     🏦 METATRADER 5 (MT5) PYTHON BRIDGE DIAGNOSTIC")
    print("=" * 65)

    bridge = MT5BrokerConnector()
    success = bridge.initialize()

    if success:
        # If terminal was running, print live candles
        df = bridge.fetch_live_candles("EURUSD", count=5)
        if df is not None:
            print("\n📈 Live Broker Feed Preview (Last 5 hourly candles):")
            print(df.to_string())
        bridge.close()
    else:
        print("ℹ️ Running in Sandbox Diagnostics Mode:")
        generate_mql_order_spec_preview()

    print("\n" + "=" * 65)
    print("  ✅ MT5 bridge code is built and ready for broker connection.")
    print("=" * 65)
