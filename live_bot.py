"""
live_bot.py

Loads an XGBoost model (supports a joblib wrapper with keys 'model', 'scaler', 'features'),
computes realtime features from MetaTrader5, runs inference, and places MT5 orders with SL/TP.

Replace CONFIG values at top as needed (SYMBOL, MODEL_PATH, VOLUME, THRESHOLD).
"""
import json
import time
import traceback
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import MetaTrader5 as mt5

# CONFIG - change these to match your setup
SYMBOL = "XAUUSD"                # the symbol your broker uses in MT5 (adjust if different)
MODEL_PATH = "models/xgboost_model.joblib"
REPORTS_DIR = Path("reports")
TV_SIGNAL_PATH = REPORTS_DIR / "tv_signal.json"
LOG_PATH = REPORTS_DIR / "live_bot.log"

VOLUME = 0.01                    # lot size (use demo and confirm allowed by broker)
THRESHOLD = 0.80                 # minimum probability to trade
SL_ATR_MULT = 2.0                # stop loss = price +/- SL_ATR_MULT * ATR
TP_ATR_MULT = 3.0                # take profit = price +/- TP_ATR_MULT * ATR
DEVIATION = 20                   # allowed slippage in points

# Demo/trading-view override (use only on demo unless you know what you're doing)
TV_FORCE = False              # set True to let TradingView alerts bypass the prob threshold
TV_FORCE_MIN_SCORE = 0.9      # if TV alert has 'score', require >= this to allow override

# Safety testing: when True the bot will NOT call mt5.order_send (logs only)
DRY_RUN = True

# Cache for loaded model & preprocessor so we don't reload every call
_cached = {"model": None, "scaler": None, "features": None, "loaded_path": None}


def log(msg):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    txt = f"{ts} - {msg}\n"
    print(txt, end="")
    # ensure reports dir exists (parents=True for safety)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(txt)


# -------- MT5 helper functions --------
def mt5_init():
    if not mt5.initialize():
        raise RuntimeError("mt5.initialize() failed: " + str(mt5.last_error()))
    mt5.symbol_select(SYMBOL, True)


def mt5_shutdown():
    try:
        mt5.shutdown()
    except Exception:
        pass


def fetch_bars(symbol=SYMBOL, timeframe=mt5.TIMEFRAME_M5, n=5000):
    rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, n)
    if rates is None or len(rates) == 0:
        return pd.DataFrame()
    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    return df


# -------- feature engineering --------
def compute_features(df):
    """
    Compute a rich set of features and return a single-row DataFrame with named columns.
    'vol_10' is log-transformed (log1p) to avoid extremely large values at runtime.
    """
    df = df.copy()

    # Basic returns
    df["return_1"] = df["close"].pct_change(1)
    df["return_3"] = df["close"].pct_change(3)

    # Moving averages and EMAs
    df["ma_5"] = df["close"].rolling(5).mean()
    df["ma_20"] = df["close"].rolling(20).mean()
    df["ema_8"] = df["close"].ewm(span=8, adjust=False).mean()
    df["ema_21"] = df["close"].ewm(span=21, adjust=False).mean()
    df["ema_spread"] = df["ema_8"] - df["ema_21"]

    # MACD
    ema12 = df["close"].ewm(span=12, adjust=False).mean()
    ema26 = df["close"].ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    df["macd"] = macd
    df["macd_signal"] = macd_signal
    df["macd_diff"] = df["macd"] - df["macd_signal"]

    # RSI 14
    delta = df["close"].diff()
    up = delta.clip(lower=0)
    down = -1 * delta.clip(upper=0)
    roll_up = up.rolling(14).mean()
    roll_down = down.rolling(14).mean()
    rs = roll_up / roll_down.replace(0, np.nan)
    df["rsi_14"] = 100 - (100 / (1 + rs))

    # True range and ATR (ensure 'atr' exists)
    df["tr"] = np.maximum(df["high"] - df["low"],
                          np.maximum((df["high"] - df["close"].shift()), (df["low"] - df["close"].shift())))
    df["atr"] = df["tr"].rolling(14).mean()
    df["atr_simple"] = df["atr"]

    # Volume features (tick_volume) - use log1p to reduce heavy tails
    if "tick_volume" in df.columns:
        vol_raw = df["tick_volume"].rolling(10).mean()
        df["vol_10"] = np.log1p(vol_raw)           # <-- log1p transform applied
    else:
        df["vol_10"] = np.nan

    # SMA50 and flag
    df["sma_50"] = df["close"].rolling(50).mean()
    df["price_above_sma"] = (df["close"] > df["sma_50"]).astype(int)

    # legacy
    df["ma_diff"] = df["ma_5"] - df["ma_20"]
    df["roc_3"] = df["close"].pct_change(3)

    last = df.iloc[-1]
    features = {
        "return_1": float(last.get("return_1", 0.0)) if not pd.isna(last.get("return_1", np.nan)) else 0.0,
        "return_3": float(last.get("return_3", 0.0)) if not pd.isna(last.get("return_3", np.nan)) else 0.0,
        "ema_8": float(last.get("ema_8", 0.0)) if not pd.isna(last.get("ema_8", np.nan)) else 0.0,
        "ema_21": float(last.get("ema_21", 0.0)) if not pd.isna(last.get("ema_21", np.nan)) else 0.0,
        "ema_spread": float(last.get("ema_spread", 0.0)) if not pd.isna(last.get("ema_spread", np.nan)) else 0.0,
        "macd": float(last.get("macd", 0.0)) if not pd.isna(last.get("macd", np.nan)) else 0.0,
        "macd_signal": float(last.get("macd_signal", 0.0)) if not pd.isna(last.get("macd_signal", np.nan)) else 0.0,
        "macd_diff": float(last.get("macd_diff", 0.0)) if not pd.isna(last.get("macd_diff", np.nan)) else 0.0,
        "rsi_14": float(last.get("rsi_14", 0.0)) if not pd.isna(last.get("rsi_14", np.nan)) else 0.0,
        "vol_10": float(last.get("vol_10", 0.0)) if not pd.isna(last.get("vol_10", np.nan)) else 0.0,
        "price_above_sma": int(last.get("price_above_sma", 0)) if not pd.isna(last.get("price_above_sma", np.nan)) else 0,
        "ma_diff": float(last.get("ma_diff", 0.0)) if not pd.isna(last.get("ma_diff", np.nan)) else 0.0,
        "atr": float(last.get("atr", 0.0)) if not pd.isna(last.get("atr", np.nan)) else 0.0,
        "atr_simple": float(last.get("atr_simple", 0.0)) if not pd.isna(last.get("atr_simple", np.nan)) else 0.0,
        "roc_3": float(last.get("roc_3", 0.0)) if not pd.isna(last.get("roc_3", np.nan)) else 0.0,
        "close": float(last.get("close", 0.0)),
    }

    return pd.DataFrame([features])


# -------- model & preprocessor loader --------
def load_model_and_preprocessor(path):
    """
    Loads path (joblib) and returns tuple (model, scaler_or_None, features_order_or_None).
    Accepts:
      - raw estimator (predict_proba)
      - dict wrapper with keys like {'model': estimator, 'scaler': scaler, 'features': [...]}
    """
    p = str(path)
    if _cached.get("loaded_path") == p and _cached.get("model") is not None:
        return _cached["model"], _cached["scaler"], _cached["features"]

    if not Path(p).exists():
        raise FileNotFoundError(f"Model path not found: {p}")

    obj = joblib.load(p)

    model = None
    scaler = None
    features = None

    # If obj itself is an estimator with predict_proba
    if hasattr(obj, "predict_proba"):
        model = obj
    elif isinstance(obj, dict):
        # Search dict values for common keys / types
        for k, v in obj.items():
            if model is None and hasattr(v, "predict_proba"):
                model = v
            if scaler is None and hasattr(v, "transform"):
                scaler = v
            if features is None and isinstance(v, (list, tuple)) and all(isinstance(x, str) for x in v):
                features = list(v)
        # Fallback to explicit keys
        if model is None and "model" in obj and hasattr(obj["model"], "predict_proba"):
            model = obj["model"]
        if scaler is None and "scaler" in obj:
            scaler = obj["scaler"]
        if features is None and "features" in obj:
            features = obj["features"]
    else:
        raise RuntimeError(f"Unsupported object type saved at {p}: {type(obj)}")

    if model is None:
        raise RuntimeError(
            f"No estimator with predict_proba found inside {p!r}; keys (if dict): {list(obj.keys()) if isinstance(obj, dict) else 'N/A'}"
        )

    _cached["loaded_path"] = p
    _cached["model"] = model
    _cached["scaler"] = scaler
    _cached["features"] = features
    return model, scaler, features


def round_price(price, digits):
    return float(round(price, digits))


def place_market_order(direction, volume, sl_price, tp_price):
    order_type = mt5.ORDER_TYPE_BUY if direction == "BUY" else mt5.ORDER_TYPE_SELL
    tick = mt5.symbol_info_tick(SYMBOL)
    if tick is None:
        raise RuntimeError("No ticks for symbol (market closed or symbol not available)")
    price = tick.ask if direction == "BUY" else tick.bid

    # If DRY_RUN is enabled, do not actually send the order — just log what would be sent.
    if DRY_RUN:
        log(f"DRY_RUN enabled — would place {direction} order: price={price} volume={volume} sl={sl_price} tp={tp_price}")
        class _R: pass
        r = _R()
        r.retcode = 0
        r.comment = "dry-run"
        r.order = 0
        return r

    req = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": SYMBOL,
        "volume": float(volume),
        "type": order_type,
        "price": float(price),
        "sl": float(sl_price),
        "tp": float(tp_price),
        "deviation": int(DEVIATION),
        "magic": 234000,
        "comment": "xgb_tv",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }
    result = mt5.order_send(req)
    return result


def get_atr_from_df(df):
    if "atr" in df.columns:
        atr = df["atr"].iloc[-1]
        if np.isnan(atr):
            atr = (df["high"] - df["low"]).tail(14).mean()
    else:
        atr = (df["high"] - df["low"]).tail(14).mean()
    return float(atr)


# -------- main inference & trading logic --------
def get_signal():
    try:
        log("=== get_signal start ===")
        if not Path(MODEL_PATH).exists():
            log(f"Model not found at {MODEL_PATH}")
            return

        # Read last TradingView alert (if present)
        tv = None
        if TV_SIGNAL_PATH.exists():
            try:
                with open(TV_SIGNAL_PATH, "r", encoding="utf-8") as f:
                    tv = json.load(f)
                log(f"Loaded TV signal: {tv}")
            except Exception as ex:
                log(f"Failed to read tv signal: {ex}")

        # Initialize MT5
        mt5_init()

        # Fetch bars & compute features
        df = fetch_bars(SYMBOL)
        if df.empty:
            log("No bars returned from MT5")
            mt5_shutdown()
            return

        features_df = compute_features(df)

        # Load model & preprocessor
        try:
            model, scaler, features_order = load_model_and_preprocessor(MODEL_PATH)
        except Exception as e:
            log(f"Failed to load model: {e}")
            mt5_shutdown()
            return

        # Align features
        if features_order:
            missing = [c for c in features_order if c not in features_df.columns]
            if missing:
                log(f"Warning: missing features {missing} in computed features; filling with 0")
                for c in missing:
                    features_df[c] = 0.0
            X_df = features_df[features_order].copy()
        else:
            X_df = features_df.copy()

        # --- clip extreme features using scaler training stats (pre-scaling) ---
        # Only runs if scaler is available and was fitted with feature_names_in_
        if scaler is not None and hasattr(scaler, "feature_names_in_"):
            try:
                fnames = list(getattr(scaler, "feature_names_in_", []))
                # choose k (3..5) to allow some variability; 5 is more permissive
                k = 5.0
                mean = np.asarray(getattr(scaler, "mean_", []))
                scale = np.asarray(getattr(scaler, "scale_", []))
                # If arrays align with fnames, apply clipping
                if len(mean) == len(fnames) == len(scale):
                    for i, fname in enumerate(fnames):
                        if fname in X_df.columns:
                            lower = mean[i] - k * scale[i]
                            upper = mean[i] + k * scale[i]
                            try:
                                X_df[fname] = X_df[fname].clip(lower=lower, upper=upper)
                            except Exception:
                                # non-numeric column — skip
                                pass
                    log(f"Pre-scale clipping applied (k={k}) using scaler stats")
            except Exception as _ex:
                log(f"Pre-scale clipping skipped due to error: {_ex}")
        # --- end clipping block ---

        # Now create the numpy array used for downstream operations (scaling/predict)
        X_arr = X_df.values

        # Apply scaler if present (improved handling)
        if scaler is not None:
            try:
                if hasattr(scaler, "feature_names_in_") and isinstance(X_df, pd.DataFrame):
                    expected = list(getattr(scaler, "feature_names_in_", []))
                    if expected:
                        # ensure all expected columns exist
                        for col in expected:
                            if col not in X_df.columns:
                                X_df[col] = 0.0
                        X_df = X_df[expected]
                    X_arr = scaler.transform(X_df)
                else:
                    X_arr = scaler.transform(X_arr)
            except Exception as ex:
                log(f"Scaler.transform failed: {ex}")
                # continue without scaler (X_arr already holds X_df.values if transform failed)

        X_arr = np.asarray(X_arr)

        # Predict probability
        try:
            prob = float(model.predict_proba(X_arr)[0, 1])
        except Exception as ex:
            log(f"Model predict_proba failed: {ex}")
            try:
                pred = model.predict(X_arr)[0]
                prob = float(pred)
            except Exception:
                mt5_shutdown()
                return

        log(f"Model probability: {prob:.4f}")

        # Direction
        tv_action = None
        if tv:
            tv_action = tv.get("action")
            if isinstance(tv_action, str):
                tv_action = tv_action.strip().upper()

        if tv_action not in ("BUY", "SELL"):
            ma_diff = features_df.loc[0, "ma_diff"] if "ma_diff" in features_df.columns else 0.0
            direction = "BUY" if ma_diff > 0 else "SELL"
            log(f"No TV action -> inferred direction {direction} from ma_diff {ma_diff:.4f}")
        else:
            direction = tv_action
            log(f"TV requested direction: {direction}")

        # Threshold check with optional TradingView override
        override = False
        if tv and TV_FORCE and isinstance(tv, dict):
            # allow TV override only when TV score is high enough (or score missing)
            score = None
            try:
                score = float(tv.get("score")) if ("score" in tv) else None
            except Exception:
                score = None
            if score is None or score >= TV_FORCE_MIN_SCORE:
                override = True
                log(f"TV override allowed (score={score})")
            else:
                log(f"TV present but score {score} < required {TV_FORCE_MIN_SCORE} -> not overriding")

        if not override:
            if prob < THRESHOLD:
                log(f"Probability {prob:.4f} < threshold {THRESHOLD} -> not trading")
                mt5_shutdown()
                return
        else:
            log(f"Overriding threshold due to TV signal (prob={prob:.4f})")

        # Pre-check symbol and ticks
        if not mt5.symbol_select(SYMBOL, True):
            log(f"Failed to select symbol {SYMBOL}")
            mt5_shutdown()
            return
        tick = mt5.symbol_info_tick(SYMBOL)
        if tick is None:
            log("No tick -> market closed or symbol not in market watch")
            mt5_shutdown()
            return

        # SL/TP
        atr = get_atr_from_df(df)
        price = tick.ask if direction == "BUY" else tick.bid
        s_info = mt5.symbol_info(SYMBOL)
        digits = s_info.digits if s_info else 2

        if direction == "BUY":
            sl = price - SL_ATR_MULT * atr
            tp = price + TP_ATR_MULT * atr
        else:
            sl = price + SL_ATR_MULT * atr
            tp = price - TP_ATR_MULT * atr

        sl = round_price(sl, digits)
        tp = round_price(tp, digits)

        log(f"Placing {direction} order at price {price:.5f} sl={sl} tp={tp} atr={atr:.5f}")

        # Volume & alignment
        if s_info is None:
            log("symbol_info returned None")
            mt5_shutdown()
            return

        min_lot = s_info.volume_min
        lot_step = s_info.volume_step if s_info.volume_step and s_info.volume_step > 0 else 0.01
        desired = max(min_lot, float(VOLUME))
        steps = round((desired - min_lot) / lot_step)
        chosen_volume = min_lot + steps * lot_step
        if chosen_volume < min_lot:
            chosen_volume = min_lot
        chosen_volume = float(round(chosen_volume, 2))

        # Place order
        res = place_market_order(direction, chosen_volume, sl, tp)
        log(f"Order send result: {res}")
        if res is None:
            log("order_send returned None")
        else:
            retcode = getattr(res, "retcode", None)
            comment = getattr(res, "comment", None)
            order = getattr(res, "order", None)
            log(f"retcode: {retcode}, order: {order}, comment: {comment}")
            if retcode != 0:
                log(f"Order not successful (retcode={retcode}). Consider logging and queueing signal.")
            else:
                log(f"Order likely successful (order id {order}).")

        mt5_shutdown()
        log("=== get_signal end ===")
    except Exception as exc:
        log("Exception in get_signal: " + str(exc))
        with open(REPORTS_DIR / "live_bot_error.log", "a", encoding="utf-8") as f:
            traceback.print_exc(file=f)
        try:
            mt5_shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    try:
        get_signal()
    except Exception as e:
        print("Error running get_signal():", e)
        raise