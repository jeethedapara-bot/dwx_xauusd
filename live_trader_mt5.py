# live_trader_mt5.py
"""
Live trader (local-time windows).
- TRADE_WINDOWS interpreted in LOCAL_TZ (default Asia/Kolkata).
- Use --once for single iteration (debug).
- DRY_RUN True by default.
- Writes reports to ./reports/live_trader2/ in the same project folder.
"""

import time
import argparse
import traceback
import csv
from pathlib import Path
from datetime import datetime, timezone

from zoneinfo import ZoneInfo  # Python 3.9+
import MetaTrader5 as mt5
import pandas as pd

# ---------- CONFIG ----------
SYMBOL = "XAUUSD"
DESIRED_VOLUME = 0.01
MAX_TRADES_PER_DAY = 3

# Interpret these windows as LOCAL_TZ times (set below). Format HH:MM (24h).
TRADE_WINDOWS = [
    ("09:15", "11:00"),
    ("13:30", "15:00"),
    ("20:00", "22:00"),
]

# Choose your local timezone here (Asia/Kolkata = IST). Change if needed.
LOCAL_TZ = ZoneInfo("Asia/Kolkata")

RSI_PERIOD = 14
RSI_LOW = 30
RSI_HIGH = 70
ATR_PERIOD = 14
MIN_LOT = 0.01
MAX_LOT = 5.0
LOT_STEP = 0.01
DRY_RUN = True

# ---------- Reports (project-relative) ----------
PROJECT_ROOT = Path(__file__).resolve().parent
REPORTS_ROOT = PROJECT_ROOT / "reports"
REPORTS_DIR = REPORTS_ROOT / "live_trader2"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

TRADES_CSV = REPORTS_DIR / "trades.csv"
LOG_FILE = REPORTS_DIR / "live_trader.log"
ERROR_FILE = REPORTS_DIR / "live_trader_error.log"

# ensure CSV header exists
if not TRADES_CSV.exists():
    with open(TRADES_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "utc_ts", "local_ts", "symbol", "direction", "volume",
            "price", "sl", "tp", "retcode", "order_id", "comment", "note"
        ])

def append_trade_row(utc_dt, local_dt, symbol, direction, volume, price, sl, tp, retcode=None, order_id=None, comment=None, note=None):
    def _safe_val(x):
        try:
            return float(x)
        except Exception:
            return ""
    row = [
        utc_dt.isoformat(), local_dt.isoformat(), symbol, direction, _safe_val(volume),
        _safe_val(price), _safe_val(sl), _safe_val(tp),
        retcode if retcode is not None else "", order_id if order_id is not None else "", str(comment) if comment else "", str(note) if note else ""
    ]
    with open(TRADES_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(row)

def log_info(msg):
    ts = datetime.now(timezone.utc).astimezone(LOCAL_TZ)
    line = f"{ts.isoformat()} INFO: {msg}\n"
    print(line, end="")
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line)

def log_error(msg):
    ts = datetime.now(timezone.utc).astimezone(LOCAL_TZ)
    line = f"{ts.isoformat()} ERROR: {msg}\n"
    print(line, end="")
    with open(ERROR_FILE, "a", encoding="utf-8") as f:
        f.write(line)

# ---------- Helpers ----------
def _safe_float(x, default=0.0):
    try:
        return float(x)
    except Exception:
        return default

def round_lot(lot, step=LOT_STEP, min_lot=MIN_LOT, max_lot=MAX_LOT):
    if lot is None:
        return min_lot
    try:
        if step and step > 0:
            rounded = round(round(lot / step) * step, 8)
        else:
            rounded = float(lot)
    except Exception:
        rounded = float(lot)
    if rounded < min_lot:
        return min_lot
    if rounded > max_lot:
        return max_lot
    return rounded

# ---------- Market data & indicators ----------
def get_recent_15m(symbol):
    rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M5, 0, 200)
    if rates is None or len(rates) == 0:
        return None
    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    df = df.set_index("time").resample("15min").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "tick_volume": "sum"}
    ).dropna()
    df = df.rename(columns={"tick_volume": "volume"})
    return df

def compute_indicators(df):
    delta = df["close"].diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    ma_up = up.ewm(alpha=1 / RSI_PERIOD, adjust=False).mean()
    ma_down = down.ewm(alpha=1 / RSI_PERIOD, adjust=False).mean()
    rs = ma_up / (ma_down + 1e-12)
    df["rsi"] = 100 - (100 / (1 + rs))
    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift()).abs()
    low_close = (df["low"] - df["close"].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df["atr"] = tr.rolling(ATR_PERIOD).mean()
    return df

def in_time_windows(ts_utc, windows, local_tz=LOCAL_TZ):
    """
    ts_utc: timezone-aware UTC datetime
    windows: list of (HH:MM, HH:MM) strings interpreted in local_tz
    Handles windows that cross midnight.
    """
    local_dt = ts_utc.astimezone(local_tz)
    t = local_dt.time()
    for a, b in windows:
        start = datetime.strptime(a, "%H:%M").time()
        end = datetime.strptime(b, "%H:%M").time()
        if start <= end:
            if start <= t <= end:
                return True
        else:
            # wraps midnight, e.g., 23:00 - 02:00
            if t >= start or t <= end:
                return True
    return False

def find_window_index_local(ts_utc, windows, local_tz=LOCAL_TZ):
    local_dt = ts_utc.astimezone(local_tz)
    t = local_dt.time()
    for idx, (a, b) in enumerate(windows):
        start = datetime.strptime(a, "%H:%M").time()
        end = datetime.strptime(b, "%H:%M").time()
        if start <= end:
            if start <= t <= end:
                return idx
        else:
            # wraps midnight
            if t >= start or t <= end:
                return idx
    return None

def todays_trade_count(symbol):
    # Use UTC day range and convert to naive datetimes for MT5 API
    start_of_day_tz = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    end_now_tz = datetime.now(timezone.utc)
    mt5_start = start_of_day_tz.replace(tzinfo=None)
    mt5_end = end_now_tz.replace(tzinfo=None)
    deals = mt5.history_deals_get(mt5_start, mt5_end)
    if deals is None:
        return 0
    return sum(1 for d in deals if getattr(d, "symbol", None) == symbol)

def place_market_order(direction, volume, sl_price, tp_price):
    tick = mt5.symbol_info_tick(SYMBOL)
    if tick is None:
        raise RuntimeError("No tick data for symbol")
    price = tick.ask if direction == "BUY" else tick.bid
    sl = _safe_float(sl_price, 0.0)
    tp = _safe_float(tp_price, 0.0)
    if DRY_RUN:
        log_info(f"[DRY_RUN] {direction} @ {price:.5f} vol={volume} sl={sl} tp={tp}")
        class R: pass
        r = R(); r.retcode = 0; r.order = 0; r.comment = "dry"
        return r
    req = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": SYMBOL,
        "volume": float(volume),
        "type": mt5.ORDER_TYPE_BUY if direction == "BUY" else mt5.ORDER_TYPE_SELL,
        "price": price,
        "sl": sl,
        "tp": tp,
        "deviation": 20,
        "magic": 234000,
        "comment": "py_live_trade",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }
    return mt5.order_send(req)

def get_atr_from_df(df):
    if "atr" in df.columns:
        atr = df["atr"].iloc[-1]
        if pd.isna(atr):
            atr = (df["high"] - df["low"]).tail(14).mean()
    else:
        atr = (df["high"] - df["low"]).tail(14).mean()
    return float(atr)

# ---------- Connect / loop ----------
def connect():
    ok = mt5.initialize()
    if not ok:
        log_error(f"mt5.initialize() returned False; last_error: {mt5.last_error()}")
    mt5.timeout = 5000

def disconnect():
    try:
        mt5.shutdown()
    except Exception:
        pass

def run_loop(once=False):
    connect()
    traded_windows = {}  # track per-day traded window indices
    try:
        iteration = 0
        while True:
            iteration += 1
            try:
                now_utc = datetime.now(timezone.utc)
                now_local = now_utc.astimezone(LOCAL_TZ)
                log_info(f"[{iteration}] now UTC: {now_utc.isoformat()} | local ({LOCAL_TZ.key}): {now_local.isoformat()}")

                window_idx = find_window_index_local(now_utc, TRADE_WINDOWS, LOCAL_TZ)
                if window_idx is None:
                    log_info("Not in trade window (local). Next check in 30s.")
                    if once: break
                    time.sleep(30)
                    continue

                # ensure set exists for today
                today_str = now_local.date().isoformat()
                if today_str not in traded_windows:
                    traded_windows[today_str] = set()

                df = get_recent_15m(SYMBOL)
                if df is None or len(df) < 20:
                    log_info("No bars returned from MT5 for symbol " + SYMBOL)
                    if once: break
                    time.sleep(30)
                    continue

                log_info("Bars returned: " + str(len(df)))
                df = compute_indicators(df)
                last = df.iloc[-1]
                log_info(f"last close={last['close']:.5f} rsi={last['rsi']:.2f} atr={last['atr']:.5f}")

                cnt = todays_trade_count(SYMBOL)
                log_info("today's trade count: " + str(cnt))
                if cnt >= MAX_TRADES_PER_DAY:
                    log_info("daily cap reached")
                    if once: break
                    time.sleep(60*5)
                    continue

                # Skip if we already traded in this window today
                if window_idx in traded_windows[today_str]:
                    log_info(f"Already traded in window index {window_idx} today; skipping.")
                    if once: break
                    time.sleep(30)
                    continue

                # Simple RSI-based signals
                if last["rsi"] < RSI_LOW and not pd.isna(last["atr"]):
                    sl = last["close"] - 1.5 * last["atr"]
                    tp = last["close"] + 3.0 * last["atr"]
                    s_info = mt5.symbol_info(SYMBOL)
                    if s_info:
                        min_lot = getattr(s_info, "volume_min", MIN_LOT) or MIN_LOT
                        step = getattr(s_info, "volume_step", LOT_STEP) or LOT_STEP
                        desired = max(min_lot, float(DESIRED_VOLUME))
                        steps = int(round((desired - min_lot) / step)) if step and step>0 else 0
                        chosen = min_lot + steps * step
                        chosen = float(round(chosen, 8))
                    else:
                        chosen = round_lot(DESIRED_VOLUME)
                    chosen = round_lot(chosen)
                    log_info("SIGNAL LONG -> chosen vol: " + str(chosen))
                    res = place_market_order("BUY", chosen, sl, tp)
                    # log result
                    utc_now = datetime.now(timezone.utc)
                    local_now = utc_now.astimezone(LOCAL_TZ)
                    try:
                        retcode = getattr(res, "retcode", None)
                        order_id = getattr(res, "order", None)
                        comment = getattr(res, "comment", None)
                        # get latest tick price for logging
                        tick = mt5.symbol_info_tick(SYMBOL)
                        price = tick.ask if tick is not None else ""
                        append_trade_row(utc_now, local_now, SYMBOL, "BUY", chosen, price, sl, tp, retcode, order_id, comment, note="dry-run" if DRY_RUN else "")
                        log_info(f"Order attempt logged: retcode={retcode} order={order_id} comment={comment}")
                    except Exception as ex:
                        log_error(f"Failed to log order result: {ex}")
                    traded_windows[today_str].add(window_idx)
                    if once: break
                    time.sleep(60)
                    continue

                if last["rsi"] > RSI_HIGH and not pd.isna(last["atr"]):
                    sl = last["close"] + 1.5 * last["atr"]
                    tp = last["close"] - 3.0 * last["atr"]
                    chosen = round_lot(DESIRED_VOLUME)
                    log_info("SIGNAL SHORT -> chosen vol: " + str(chosen))
                    res = place_market_order("SELL", chosen, sl, tp)
                    utc_now = datetime.now(timezone.utc)
                    local_now = utc_now.astimezone(LOCAL_TZ)
                    try:
                        retcode = getattr(res, "retcode", None)
                        order_id = getattr(res, "order", None)
                        comment = getattr(res, "comment", None)
                        tick = mt5.symbol_info_tick(SYMBOL)
                        price = tick.bid if tick is not None else ""
                        append_trade_row(utc_now, local_now, SYMBOL, "SELL", chosen, price, sl, tp, retcode, order_id, comment, note="dry-run" if DRY_RUN else "")
                        log_info(f"Order attempt logged: retcode={retcode} order={order_id} comment={comment}")
                    except Exception as ex:
                        log_error(f"Failed to log order result: {ex}")
                    traded_windows[today_str].add(window_idx)
                    if once: break
                    time.sleep(60)
                    continue

                log_info("No signal this iteration.")
                if once: break
                time.sleep(30)

            except KeyboardInterrupt:
                log_info("Interrupted by user.")
                break
            except Exception as e:
                log_error("Exception in loop: " + str(e))
                traceback.print_exc()
                if once: break
                time.sleep(5)
    finally:
        log_info("Disconnecting MT5 (final).")
        disconnect()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true", help="Run single iteration and exit (debug).")
    args = parser.parse_args()
    try:
        run_loop(once=args.once)
    except KeyboardInterrupt:
        log_info("Interrupted by user (main).")
        disconnect()
    except Exception as e:
        log_error("Fatal exception: " + str(e))
        traceback.print_exc()
        disconnect()