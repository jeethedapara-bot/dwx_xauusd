# data_fetch.py
# Unified data fetch: prefer MT5 (intraday), fallback to yfinance for multi-year daily history.
import pandas as pd
import MetaTrader5 as mt5
import yfinance as yf
from datetime import datetime, timedelta

YF_TICKER_CANDIDATES = ["XAUUSD=X", "GC=F", "XAUUSD"]

def fetch_data_yfinance(symbol="XAUUSD", years=5, interval="1d", ticker_candidates=None):
    if ticker_candidates is None:
        ticker_candidates = YF_TICKER_CANDIDATES
    period = f"{years}y"
    for tk in ticker_candidates:
        try:
            t = yf.Ticker(tk)
            df = t.history(period=period, interval=interval, auto_adjust=False)
            if df is None or df.empty:
                continue
            df = df.rename(columns={"Open":"open","High":"high","Low":"low","Close":"close","Volume":"volume"})
            try:
                df.index = df.index.tz_localize(None)
            except Exception:
                pass
            df = df[["open","high","low","close","volume"]]
            df = df.reset_index().rename(columns={"index":"time"}).set_index("time")
            return df
        except Exception:
            continue
    raise RuntimeError(f"yfinance failed for {ticker_candidates}")

def fetch_data(symbol="XAUUSD", source="mt5", timeframe=mt5.TIMEFRAME_M5, nbars=5000, years=2):
    """
    source: 'mt5' preferred for intraday; if fails, fallback to yfinance daily for 'years' years.
    Returns DataFrame indexed by time with columns open, high, low, close, volume.
    """
    if source == "yfinance":
        return fetch_data_yfinance(symbol=symbol, years=years, interval="1d")
    # try MT5
    try:
        if not mt5.initialize():
            raise RuntimeError("MT5 initialize failed")
        if mt5.symbol_info(symbol) is None:
            try:
                mt5.symbol_select(symbol, True)
            except Exception:
                pass
        rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, nbars)
        mt5.shutdown()
        if rates is None or len(rates) == 0:
            raise RuntimeError("MT5 returned no rates")
        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        df = df.set_index('time')
        if 'tick_volume' in df.columns and 'volume' not in df.columns:
            df = df.rename(columns={'tick_volume':'volume'})
        df = df[['open','high','low','close','volume']]
        return df
    except Exception as e:
        print("MT5 fetch failed, falling back to yfinance daily:", e)
        return fetch_data_yfinance(symbol=symbol, years=years, interval="1d")