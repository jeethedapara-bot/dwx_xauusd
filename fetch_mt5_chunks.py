# fetch_mt5_chunks.py
import os
import pandas as pd
import time
import MetaTrader5 as mt5

SYMBOL = "XAUUSD"            # change to the broker symbol you confirmed
TIMEFRAME = mt5.TIMEFRAME_M5
TOTAL_BARS = 210240         # ~2 years of M5
CHUNK = 50000               # safe chunk size; reduce if your broker limits
OUTPATH = "data/xauusd_m5_2y.parquet"

def fetch_chunks(symbol, timeframe, total_bars, chunk):
    if not mt5.initialize():
        raise RuntimeError("mt5.initialize() failed — start MT5 terminal and log in.")
    try:
        all_chunks = []
        fetched = 0
        while fetched < total_bars:
            to_get = min(chunk, total_bars - fetched)
            print(f"Requesting chunk start_pos={fetched} count={to_get} ...")
            rates = mt5.copy_rates_from_pos(symbol, timeframe, fetched, to_get)
            if rates is None or len(rates) == 0:
                print("No more bars returned by MT5 (broker limit or no older history).")
                break
            df = pd.DataFrame(rates)
            df['time'] = pd.to_datetime(df['time'], unit='s')
            df = df.set_index('time')
            if 'tick_volume' in df.columns and 'volume' not in df.columns:
                df = df.rename(columns={'tick_volume':'volume'})
            df = df[['open','high','low','close','volume']]
            all_chunks.append(df)
            fetched += len(df)
            print("Fetched chunk rows:", len(df), " total so far:", fetched)
            # small pause to avoid hammering terminal
            time.sleep(0.5)
        if not all_chunks:
            return pd.DataFrame()
        big = pd.concat(all_chunks, axis=0)
        # remove duplicates and sort
        big = big[~big.index.duplicated(keep='first')].sort_index()
        return big
    finally:
        try:
            mt5.shutdown()
        except Exception:
            pass

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    df = fetch_chunks(SYMBOL, TIMEFRAME, TOTAL_BARS, CHUNK)
    print("Final rows:", len(df))
    if len(df):
        df.to_parquet(OUTPATH)
        print("Saved to", OUTPATH)
        print("Time range:", df.index.min(), "->", df.index.max())
    else:
        print("No data saved. MT5 returned nothing or failed early.")