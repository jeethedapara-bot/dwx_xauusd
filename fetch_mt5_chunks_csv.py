# inside fetch_mt5_chunks_csv.py
import os, time, pandas as pd, MetaTrader5 as mt5

SYMBOL = "XAUUSD"
TIMEFRAME = mt5.TIMEFRAME_M5
TOTAL_BARS = 210240
CHUNK = 50000
OUTCSV = "data/xauusd_m5_chunks.csv"

os.makedirs("data", exist_ok=True)
if not mt5.initialize():
    raise SystemExit("MT5 initialize failed - start terminal and log in")
try:
    fetched = 0
    first = True
    while fetched < TOTAL_BARS:
        to_get = min(CHUNK, TOTAL_BARS - fetched)
        print(f"Requesting chunk start_pos={fetched} count={to_get} ...")
        rates = mt5.copy_rates_from_pos(SYMBOL, TIMEFRAME, fetched, to_get)
        # <-- FIX: explicit None/length check (no "if not rates")
        if rates is None or len(rates) == 0:
            print("No more bars returned by MT5 (broker limit or no older history). Type:", type(rates))
            break
        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        df = df.set_index('time')[['open','high','low','close','tick_volume']].rename(columns={'tick_volume':'volume'})
        if first:
            df.to_csv(OUTCSV)
            first = False
        else:
            df.to_csv(OUTCSV, mode="a", header=False)
        fetched += len(df)
        print("Fetched", len(df), "rows; total so far:", fetched)
        time.sleep(0.5)
finally:
    mt5.shutdown()

print("Done. Saved CSV:", OUTCSV)