# xgboost_bot.py
"""
Train XGBoost on XAUUSD using MetaTrader5 data and save model to models/xgboost_model.joblib
"""

import os
import pandas as pd
import numpy as np
import MetaTrader5 as mt5
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier
import joblib
import tqdm
import warnings
warnings.filterwarnings('ignore')

# CONFIG
SYMBOL = "XAUUSD"              # change if your broker uses different name
MT5_TIMEFRAME = mt5.TIMEFRAME_M5   # M5 (5-minute). Use TIMEFRAME_D1 for daily
NBARS = 5000                   # number of bars to fetch for training (increase if you want more history)
MODEL_SAVE_PATH = "models/xgboost_model.joblib"

def fetch_data_mt5(symbol=SYMBOL, timeframe=MT5_TIMEFRAME, nbars=NBARS):
    if not mt5.initialize():
        raise RuntimeError("MT5 initialize() failed. Make sure terminal is running.")
    # ensure symbol in Market Watch
    if mt5.symbol_info(symbol) is None:
        mt5.symbol_select(symbol, True)
    rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, nbars)
    mt5.shutdown()
    if rates is None or len(rates) == 0:
        raise RuntimeError(f"No rates returned for {symbol}")
    df = pd.DataFrame(rates)
    df['time'] = pd.to_datetime(df['time'], unit='s')
    df.set_index('time', inplace=True)
    if 'tick_volume' in df.columns and 'volume' not in df.columns:
        df.rename(columns={'tick_volume':'volume'}, inplace=True)
    df = df[['open','high','low','close','volume']]
    df.columns = [c.lower() for c in df.columns]
    return df

def compute_features(df):
    df = df.copy()
    df['return_1'] = df['close'].pct_change().fillna(0)
    df['ema_8'] = df['close'].ewm(span=8, adjust=False).mean()
    df['ema_21'] = df['close'].ewm(span=21, adjust=False).mean()
    df['ema_spread'] = (df['ema_8'] - df['ema_21']).fillna(0)
    ema_12 = df['close'].ewm(span=12, adjust=False).mean()
    ema_26 = df['close'].ewm(span=26, adjust=False).mean()
    df['macd'] = (ema_12 - ema_26).fillna(0)
    df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
    df['macd_diff'] = (df['macd'] - df['macd_signal']).fillna(0)
    delta = df['close'].diff().fillna(0)
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean().fillna(0)
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean().fillna(0)
    rs = gain / (loss + 1e-10)
    df['rsi_14'] = (100 - (100 / (1 + rs))).fillna(50)
    tr1 = df['high'] - df['low']
    tr2 = (df['high'] - df['close'].shift()).abs()
    tr3 = (df['low'] - df['close'].shift()).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    df['atr'] = tr.rolling(window=14).mean().fillna(tr.mean())
    df['vol_10'] = df['close'].rolling(10).std().fillna(df['close'].std())
    df['price_sma_20'] = df['close'].rolling(20).mean().fillna(df['close'].mean())
    df['price_above_sma'] = 0.0
    # drop rows with critical NaNs
    critical = ['close','high','low','atr','rsi_14']
    df = df.dropna(subset=critical)
    return df

def label_data(df, sl_atr_mult=1.0, tp_atr_mult=2.0, max_bars=48):
    df = df.copy()
    labels = []
    exit_types = []
    closes = df['close'].values
    highs = df['high'].values
    lows = df['low'].values
    atrs = df['atr'].values
    n = len(df)
    for i in range(n-1):
        atr = atrs[i]
        if atr <= 0:
            labels.append(0); exit_types.append('invalid'); continue
        entry = closes[i]
        sl = entry - sl_atr_mult * atr
        tp = entry + tp_atr_mult * atr
        label=0; exit_type='timeout'
        for j in range(i+1, min(n, i+1+max_bars)):
            if highs[j] >= tp:
                label=1; exit_type='tp'; break
            if lows[j] <= sl:
                label=0; exit_type='sl'; break
        labels.append(label); exit_types.append(exit_type)
    labels.append(0); exit_types.append('last')
    df['label']=labels; df['exit_type']=exit_types
    df = df[df['exit_type']!='invalid']
    df = df[df['exit_type']!='last']
    return df

def train_xgboost(df, save_path=MODEL_SAVE_PATH):
    feature_cols = ['return_1','ema_8','ema_21','ema_spread','macd','macd_signal','macd_diff','rsi_14','atr','vol_10','price_above_sma']
    X = df[feature_cols].copy()
    y = df['label'].astype(int).values
    if len(X) < 50:
        print("Not enough data to train:", len(X))
        return None, None
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    scaler = StandardScaler(); X_train_s = scaler.fit_transform(X_train); X_test_s = scaler.transform(X_test)
    base_model = XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=0)
    model = CalibratedClassifierCV(base_model, cv=3, method='isotonic')
    model.fit(X_train_s, y_train)
    preds = model.predict_proba(X_test_s)[:,1]
    from sklearn.metrics import roc_auc_score, accuracy_score
    auc = roc_auc_score(y_test, preds)
    acc = accuracy_score(y_test, preds >= 0.5)
    print(f"AUC: {auc:.4f}, Acc: {acc:.4f}, Samples: {len(X)}")
    os.makedirs("models", exist_ok=True)
    joblib.dump({'model': model, 'scaler': scaler, 'features': feature_cols}, save_path)
    print("Saved model to", save_path)
    return model, scaler

if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)
    print("Fetching MT5 data for", SYMBOL)
    df = fetch_data_mt5()
    print("Fetched rows:", len(df))
    df = compute_features(df)
    print("Computed features. rows:", len(df))
    df = label_data(df)
    print("Labeled rows:", len(df))
    model, scaler = train_xgboost(df)