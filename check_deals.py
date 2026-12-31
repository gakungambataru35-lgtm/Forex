import datetime
import MetaTrader5 as mt5

mt5.initialize()
now = datetime.datetime.now()
deals = mt5.history_deals_get(now - datetime.timedelta(days=4), now + datetime.timedelta(days=1))
for d in deals or []:
    print(datetime.datetime.fromtimestamp(d.time), d.symbol, "magic", d.magic,
          "entry", d.entry, "profit", d.profit, "reason", d.reason)
mt5.shutdown()
