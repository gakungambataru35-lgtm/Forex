import importlib.util
import MetaTrader5 as mt5

spec = importlib.util.spec_from_file_location("mt5_mod", "12_mt5_bridge.py")
mt5_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mt5_mod)

SYMBOL = "EURUSD"   # must match the exact name in Market Watch

bridge = mt5_mod.MT5BrokerConnector()
if bridge.initialize():
    try:
        account = mt5.account_info()
        if account is None or account.trade_mode != mt5.ACCOUNT_TRADE_MODE_DEMO:
            mode = getattr(account, "trade_mode", None)
            print(f"❌ Aborting: account is not a DEMO account (trade_mode={mode}).")
        else:
            mt5.symbol_select(SYMBOL, True)
            tick = mt5.symbol_info_tick(SYMBOL)
            if tick is None or tick.ask <= 0:
                print(f"❌ Failed to read live ask price for {SYMBOL}: {mt5.last_error()}")
            else:
                price = tick.ask
                sl, tp = price - 0.0030, price + 0.0005   # 30 pip stop, 5 pip target
                bridge.place_market_order(SYMBOL, mt5.ORDER_TYPE_BUY, 0.01, sl, tp, comment="plumbing-test")
    finally:
        bridge.close()
