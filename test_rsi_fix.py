# test_rsi_fix.py
import joblib, numpy as np
from live_bot import fetch_bars, compute_features, load_model_and_preprocessor
import MetaTrader5 as mt5

mt5.initialize()
df = fetch_bars('XAUUSD', mt5.TIMEFRAME_M5, 500)
X_df = compute_features(df)
mt5.shutdown()

model, scaler, features = load_model_and_preprocessor('models/xgboost_model.joblib')

# align & fill
for c in features:
    if c not in X_df.columns:
        X_df[c] = 0.0
X_df = X_df[features].copy()

print("original X:", X_df.iloc[0].to_dict())

# replace rsi_14 with scaler mean if present
if scaler is not None and hasattr(scaler, 'feature_names_in_'):
    fnames = list(getattr(scaler, 'feature_names_in_'))
    if 'rsi_14' in fnames:
        i = fnames.index('rsi_14')
        mean = getattr(scaler, 'mean_')[i]
        print("Replacing rsi_14 with training mean:", mean)
        X_df.iloc[0, i] = mean

# scale & predict
if scaler is not None:
    X_scaled = scaler.transform(X_df)
else:
    X_scaled = X_df.values

print("X_scaled:", X_scaled.tolist())
print("pred prob after rsi->mean:", float(model.predict_proba(X_scaled)[0,1]))