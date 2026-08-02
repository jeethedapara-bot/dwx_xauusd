# test_mt5.py
import MetaTrader5 as mt5
import pandas as pd
from datetime import datetime

if not mt5.initialize():
    print("MT5 initialize() failed. Start MT5 terminal and enable API access.")
    mt5.shutdown()
    exit(1)

candidates = ["XAUUSD", "XAUUSDm", "XAUUSD.r", "GOLD", "GC=F"]
for s in candidates:
    info = mt5.symbol_info(s)
    print(s, "found?" , info is not None)

# Try to fetch 10 M5 bars
sym = "XAUUSD"  # change to the symbol that exists for your broker if needed
rates = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_M5, 0, 10)
mt5.shutdown()
if rates is None:
    print("No rates for", sym)
else:
    df = pd.DataFrame(rates)
    df['time'] = pd.to_datetime(df['time'], unit='s')
    df.set_index('time', inplace=True)
    print(df[['open','high','low','close']].tail())