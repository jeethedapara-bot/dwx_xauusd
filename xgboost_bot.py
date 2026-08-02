"""
Complete XAUUSD Trading Bot using XGBoost
- Fetch data
- Compute features
- Label trades
- Train XGBoost model
- Backtest
- Live alerts
"""

import os
import pandas as pd
import numpy as np
import yfinance as yf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier
from ta.trend import EMAIndicator, MACD
from ta.momentum import RSIIndicator
from ta.volatility import AverageTrueRange
import joblib
import tqdm

# ============== STEP 1: FETCH DATA ==============
def fetch_data(symbol="GC=F", interval="1d", period="2y"):
    """Download Gold OHLCV data - daily bars"""
    print(f"Fetching {symbol} data (daily)...")
    df = yf.download(tickers=symbol, interval="1d", period="2y", progress=False)
    
    if df.empty:
        raise RuntimeError("No data returned - try a different symbol")
    
    df = df.rename(columns={"Open":"open","High":"high","Low":"low","Close":"close","Volume":"volume"})
    df.index.name = "datetime"
    return df
# ============== STEP 2: COMPUTE FEATURES ==============
def compute_features(df):
    """Calculate technical indicators"""
    df = df.copy()
    
    # Make sure close is 1D
    close = df['close'].values.flatten()
    high = df['high'].values.flatten()
    low = df['low'].values.flatten()
    
    df['return_1'] = df['close'].pct_change()
    df['ema_8'] = df['close'].ewm(span=8, adjust=False).mean()
    df['ema_21'] = df['close'].ewm(span=21, adjust=False).mean()
    df['ema_spread'] = df['ema_8'] - df['ema_21']
    
    # MACD manually
    ema_12 = df['close'].ewm(span=12, adjust=False).mean()
    ema_26 = df['close'].ewm(span=26, adjust=False).mean()
    df['macd'] = ema_12 - ema_26
    df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
    df['macd_diff'] = df['macd'] - df['macd_signal']
    
    # RSI manually
    delta = df['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['rsi_14'] = 100 - (100 / (1 + rs))
    
    # ATR manually
    df['tr'] = np.maximum(
        high - low,
        np.maximum(
            np.abs(high - df['close'].shift()),
            np.abs(low - df['close'].shift())
        )
    )
    df['atr'] = df['tr'].rolling(window=14).mean()
    
    # Other indicators
    df['vol_10'] = df['close'].rolling(10).std()
    df['price_sma_20'] = df['close'].rolling(20).mean()
    df['price_above_sma'] = (df['close'] - df['price_sma_20']) / df['price_sma_20']
    
    df = df.dropna()
    return df

# ============== STEP 3: LABEL DATA ==============
def label_data(df, sl_atr_mult=1.0, tp_atr_mult=2.0, max_bars=48):
    """Label LONG trades: 1 if TP hit before SL, 0 otherwise"""
    df = df.copy()
    labels = []
    exit_types = []
    
    closes = df['close'].values
    highs = df['high'].values
    lows = df['low'].values
    atrs = df['atr'].values
    n = len(df)
    
    for i in tqdm.tqdm(range(n-1)):
        atr = atrs[i]
        if np.isnan(atr) or atr <= 0:
            labels.append(np.nan)
            exit_types.append(None)
            continue
        
        entry_price = closes[i]
        sl = entry_price - sl_atr_mult * atr
        tp = entry_price + tp_atr_mult * atr
        
        label = 0
        exit_type = 'timeout'
        
        for j in range(i+1, min(n, i+1+max_bars)):
            if highs[j] >= tp:
                label = 1
                exit_type = 'tp'
                break
            if lows[j] <= sl:
                label = 0
                exit_type = 'sl'
                break
        
        labels.append(label)
        exit_types.append(exit_type)
    
    df['label'] = labels
    df['exit_type'] = exit_types
    df = df.dropna(subset=['label'])
    return df

# ============== STEP 4: TRAIN XGBOOST ==============
def train_xgboost(df, save_path="xgboost_model.joblib"):
    """Train XGBoost classifier"""
    print("Training XGBoost model...")
    
    feature_cols = ['return_1','ema_8','ema_21','ema_spread','macd','macd_signal','macd_diff','rsi_14','atr','vol_10','price_above_sma']
    X = df[feature_cols].copy()
    y = df['label'].astype(int).values
    
    # Clean NaN
    mask = X.notnull().all(axis=1)
    X = X[mask]
    y = y[mask]
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    
    # Scale features
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    
    # Train XGBoost with probability calibration
    base_model = XGBClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=0
    )
    
    model = CalibratedClassifierCV(base_model, cv=3, method='isotonic')
    model.fit(X_train_s, y_train)
    
    # Evaluate
    preds = model.predict_proba(X_test_s)[:,1]
    from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score
    auc = roc_auc_score(y_test, preds)
    acc = accuracy_score(y_test, preds >= 0.5)
    prec = precision_score(y_test, preds >= 0.5)
    recall = recall_score(y_test, preds >= 0.5)
    
    print(f"AUC: {auc:.4f}  Acc: {acc:.4f}  Precision: {prec:.4f}  Recall: {recall:.4f}")
    
    # Save
    os.makedirs("models", exist_ok=True)
    joblib.dump({'model': model, 'scaler': scaler, 'features': feature_cols}, os.path.join("models", save_path))
    print(f"Model saved to models/{save_path}")
    
    return model, scaler

# ============== STEP 5: BACKTEST ==============
def backtest(df, model_path="models/xgboost_model.joblib", threshold=0.65, risk_per_trade=0.01, equity_start=10000):
    """Backtest the XGBoost bot"""
    print(f"Backtesting (threshold={threshold})...")
    
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}")
        return
    
    m = joblib.load(model_path)
    model, scaler = m['model'], m['scaler']
    features = m['features']
    
    X = df[features].copy()
    Xs = scaler.transform(X)
    probs = model.predict_proba(Xs)[:,1]
    df['p_win'] = probs
    
    equity = equity_start
    trades = []
    
    for i in range(len(df)-1):
        if df['p_win'].iloc[i] >= threshold:
            entry_price = df['close'].iloc[i+1]
            atr = df['atr'].iloc[i]
            sl = entry_price - 1.0*atr
            tp = entry_price + 2.0*atr
            
            # Find exit
            exit_price = None
            exit_type = 'timeout'
            for j in range(i+1, min(len(df), i+1+48)):
                if df['high'].iloc[j] >= tp:
                    exit_price = tp
                    exit_type = 'tp'
                    break
                if df['low'].iloc[j] <= sl:
                    exit_price = sl
                    exit_type = 'sl'
                    break
            
            if exit_price is None:
                exit_price = df['close'].iloc[min(len(df)-1, i+48)]
                exit_type = 'timeout'
            
            pnl = (exit_price - entry_price) * 100  # Simplified calc (1 unit)
            equity += pnl
            
            trades.append({
                'date': df.index[i+1],
                'entry': entry_price,
                'exit': exit_price,
                'type': exit_type,
                'p_win': df['p_win'].iloc[i],
                'pnl': pnl,
                'equity': equity
            })
    
    trades_df = pd.DataFrame(trades)
    
    if len(trades_df) > 0:
        wins = len(trades_df[trades_df['type']=='tp'])
        win_rate = wins / len(trades_df)
        total_pnl = trades_df['pnl'].sum()
        max_equity = trades_df['equity'].max()
        min_equity = trades_df['equity'].min()
        max_drawdown = (min_equity - equity_start) / equity_start
        
        print(f"\n=== BACKTEST RESULTS ===")
        print(f"Total Trades: {len(trades_df)}")
        print(f"Win Rate: {win_rate:.2%}")
        print(f"Total PnL: {total_pnl:.2f}")
        print(f"Final Equity: {equity:.2f}")
        print(f"Max Drawdown: {max_drawdown:.2%}")
        print(f"========================\n")
        
        os.makedirs("reports", exist_ok=True)
        trades_df.to_csv("reports/trades_backtest.csv", index=False)
        print("Trades saved to reports/trades_backtest.csv")
    else:
        print("No trades generated")
    
    return trades_df

# ============== STEP 6: LIVE SCORING ==============
def score_latest():
    """Score latest XAUUSD price and suggest entry"""
    model_path = "models/xgboost_model.joblib"
    
    if not os.path.exists(model_path):
        print("Model not found. Train first!")
        return
    
    m = joblib.load(model_path)
    model, scaler = m['model'], m['scaler']
    features = m['features']
    
    # Get latest data
    df = fetch_data()
    df = compute_features(df)
    
    if len(df) < 1:
        print("Not enough data")
        return
    
    X = df[features].copy()
    X = X.dropna()
    if len(X) < 1:
        return
    
    Xs = scaler.transform(X.iloc[-1:])
    prob = model.predict_proba(Xs)[0,1]
    
    current_price = df['close'].iloc[-1]
    atr = df['atr'].iloc[-1]
    sl = current_price - 1.0*atr
    tp = current_price + 2.0*atr
    
    print(f"\n=== LIVE SIGNAL ===")
    print(f"Price: {current_price:.2f}")
    print(f"P(Win): {prob:.2%}")
    print(f"SL: {sl:.2f}")
    print(f"TP: {tp:.2f}")
    print(f"ATR: {atr:.4f}")
    
    if prob >= 0.65:
        print(f"✅ SIGNAL: BUY (Prob={prob:.2%})")
    else:
        print(f"❌ No signal (Prob={prob:.2%})")
    print("==================\n")

# ============== MAIN ==============
if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)
    
    # Step 1: Fetch
    df = fetch_data()
    print(f"Fetched {len(df)} rows")
    
    # Step 2: Features
    df = compute_features(df)
    print(f"After features: {len(df)} rows")
    
    # Step 3: Label
    df = label_data(df)
    print(f"After labeling: {len(df)} rows")
    
    # Step 4: Train
    model, scaler = train_xgboost(df)
    
    # Step 5: Backtest
    trades = backtest(df)
    
    # Step 6: Live score
    score_latest()