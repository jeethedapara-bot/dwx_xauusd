# backtest.py
"""
Simple backtest using live_bot's feature calc + saved model.
Notes / limitations:
- Requires MetaTrader5 terminal running and logged in (fetch_bars uses mt5.copy_rates_from_pos).
- Entry is simulated at next-bar open. SL/TP checked by subsequent bar high/low (first hit).
- This is a single-run estimator; use walk-forward and out-of-sample tests for production.
- Produces trades.csv with trade records and prints summary metrics.
"""
import math
import csv
import time
from pathlib import Path
import numpy as np
import pandas as pd
import MetaTrader5 as mt5

import live_bot

# Config - tweak these
SYMBOL = live_bot.SYMBOL
TIMEFRAME = mt5.TIMEFRAME_M5
N_BARS = 5000             # bars to fetch (increase if you have history)
THRESHOLD = live_bot.THRESHOLD
MODEL_PATH = live_bot.MODEL_PATH
SL_ATR_MULT = live_bot.SL_ATR_MULT
TP_ATR_MULT = live_bot.TP_ATR_MULT

OUT_CSV = Path("backtest_trades.csv")

def fetch_history():
    ok = mt5.initialize()
    if not ok:
        raise RuntimeError("mt5.initialize failed: " + str(mt5.last_error()))
    bars = live_bot.fetch_bars(SYMBOL, TIMEFRAME, N_BARS)
    mt5.shutdown()
    if bars.empty:
        raise RuntimeError("No bars fetched")
    return bars.reset_index(drop=True)

def load_model():
    model, scaler, features_order = live_bot.load_model_and_preprocessor(MODEL_PATH)
    return model, scaler, features_order

def prepare_X(features_df, features_order, scaler):
    # align features like live_bot
    if features_order:
        missing = [c for c in features_order if c not in features_df.columns]
        for c in missing:
            features_df[c] = 0.0
        X_df = features_df[features_order].copy()
    else:
        X_df = features_df.copy()
    if scaler is not None:
        try:
            if hasattr(scaler, "feature_names_in_"):
                expected = list(getattr(scaler, "feature_names_in_", []))
                for col in expected:
                    if col not in X_df.columns:
                        X_df[col] = 0.0
                X_df = X_df[expected]
                X_arr = scaler.transform(X_df)
            else:
                X_arr = scaler.transform(X_df.values)
        except Exception:
            X_arr = X_df.values
    else:
        X_arr = X_df.values
    return np.asarray(X_arr), X_df

def simulate(bars, model, scaler, features_order):
    trades = []
    i = 60  # warmup start index (ensure indicators available)
    last_index = len(bars) - 2  # we reference i+1 for entry
    while i <= last_index:
        # use history up to i (inclusive) to compute features (so no lookahead)
        hist = bars.iloc[: i + 1].copy()
        try:
            features_df = live_bot.compute_features(hist)
        except Exception as e:
            # skip if feature failure
            i += 1
            continue

        X_arr, X_df = prepare_X(features_df, features_order, scaler)

        # model probability
        try:
            prob = float(model.predict_proba(X_arr)[0, 1])
        except Exception:
            try:
                prob = float(model.predict(X_arr)[0])
            except Exception:
                i += 1
                continue

        if prob >= THRESHOLD:
            # determine direction same as live_bot logic
            ma_diff = X_df.loc[0, "ma_diff"] if "ma_diff" in X_df.columns else 0.0
            direction = "BUY" if ma_diff > 0 else "SELL"

            # entry at next bar open
            entry_idx = i + 1
            entry_price = float(bars.at[entry_idx, "open"])
            atr = live_bot.get_atr_from_df(hist)
            if atr <= 0 or math.isnan(atr):
                atr = (hist["high"] - hist["low"]).tail(14).mean()
                if math.isnan(atr) or atr == 0:
                    i += 1
                    continue

            if direction == "BUY":
                sl = entry_price - SL_ATR_MULT * atr
                tp = entry_price + TP_ATR_MULT * atr
            else:
                sl = entry_price + SL_ATR_MULT * atr
                tp = entry_price - TP_ATR_MULT * atr

            # search forward for SL/TP hit (first hit wins); check bar-by-bar
            exit_price = None
            exit_idx = None
            outcome = None
            for j in range(entry_idx, len(bars)):
                high = float(bars.at[j, "high"])
                low = float(bars.at[j, "low"])
                # For BUY: if high >= tp -> win; elif low <= sl -> loss
                if direction == "BUY":
                    if high >= tp:
                        exit_price = tp
                        exit_idx = j
                        outcome = "TP"
                        break
                    if low <= sl:
                        exit_price = sl
                        exit_idx = j
                        outcome = "SL"
                        break
                else:
                    if low <= tp:
                        exit_price = tp
                        exit_idx = j
                        outcome = "TP"
                        break
                    if high >= sl:
                        exit_price = sl
                        exit_idx = j
                        outcome = "SL"
                        break
            # If neither SL nor TP hit to end of data, exit at last close
            if exit_price is None:
                exit_idx = len(bars) - 1
                exit_price = float(bars.at[exit_idx, "close"])
                # mark as 'end' (could be unrealized)
                outcome = "END"

            # P/L calculation (fractional return)
            ret = (exit_price - entry_price) / entry_price
            if direction == "SELL":
                ret = -ret

            trades.append({
                "entry_idx": entry_idx,
                "entry_time": bars.at[entry_idx, "time"],
                "direction": direction,
                "prob": prob,
                "entry_price": entry_price,
                "exit_idx": exit_idx,
                "exit_time": bars.at[exit_idx, "time"],
                "exit_price": exit_price,
                "outcome": outcome,
                "atr": atr,
                "sl": sl,
                "tp": tp,
                "return": ret,
            })

            # jump past exit index to avoid overlapping trades (simple rule)
            i = exit_idx + 1
            continue

        i += 1

    return trades

def analyze(trades):
    if not trades:
        print("No trades simulated.")
        return
    df = pd.DataFrame(trades)
    total = len(df)
    wins = df[df["return"] > 0]
    losses = df[df["return"] <= 0]
    win_rate = len(wins) / total
    avg_win = wins["return"].mean() if len(wins) else 0.0
    avg_loss = losses["return"].mean() if len(losses) else 0.0
    gross_win = wins["return"].sum()
    gross_loss = -losses["return"].sum()
    profit_factor = (gross_win / gross_loss) if gross_loss > 0 else float("inf")
    expectancy = ( (len(wins)/total) * avg_win ) + ( (len(losses)/total) * avg_loss )
    cumulative = df["return"].cumsum()
    total_return = df["return"].sum()

    print("=== Backtest summary ===")
    print(f"Trades: {total}")
    print(f"Win rate: {win_rate:.3%} ({len(wins)} wins, {len(losses)} losses)")
    print(f"Avg win: {avg_win:.4%}, Avg loss: {avg_loss:.4%}")
    print(f"Gross win: {gross_win:.4%}, Gross loss: {gross_loss:.4%}")
    print(f"Profit factor: {profit_factor:.3f}")
    print(f"Expectancy (per trade): {expectancy:.4%}")
    print(f"Total return (sum of returns): {total_return:.4%}")
    print("")
    return df, cumulative

def save_trades(df):
    df.to_csv(OUT_CSV, index=False)
    print(f"Saved trades to {OUT_CSV}")

def main():
    print("Fetching bars from MT5 (this requires terminal running & logged in)...")
    bars = fetch_history()
    print(f"Fetched {len(bars)} bars, from {bars.at[0,'time']} to {bars.at[len(bars)-1,'time']}")
    model, scaler, features_order = load_model()
    print("Model loaded.")
    trades = simulate(bars, model, scaler, features_order)
    df_trades, cumulative = analyze(trades)
    if df_trades is not None:
        save_trades(df_trades)
        # optionally print first few trades
        print(df_trades.head(10).to_string(index=False))
    print("Done.")

if __name__ == "__main__":
    main()