# check_probs.py
import joblib
import numpy as np
from live_bot import fetch_bars, compute_features, load_model_and_preprocessor
import MetaTrader5 as mt5

mt5.initialize()
df = fetch_bars('XAUUSD', mt5.TIMEFRAME_M5, 500)
X_df = compute_features(df)
mt5.shutdown()

wrapper = joblib.load('models/xgboost_model.joblib')
model, scaler, features_order = load_model_and_preprocessor('models/xgboost_model.joblib')

print("features_order:", features_order)
# align runtime features
if features_order:
    for c in features_order:
        if c not in X_df.columns:
            X_df[c] = 0.0
    X_df = X_df[features_order].copy()

print("X_df values:", X_df.iloc[0].to_dict())

# scaled current
if scaler is not None:
    try:
        X_scaled = scaler.transform(X_df)
    except Exception as e:
        print("Scaler.transform failed:", e)
        X_scaled = X_df.values
else:
    X_scaled = X_df.values

print("X_scaled:", X_scaled.tolist())
print("probability at current X:", float(model.predict_proba(X_scaled)[0,1]))

# probability at training mean (if scaler has mean_)
if scaler is not None and hasattr(scaler, "mean_"):
    X_mean = np.asarray(scaler.mean_).reshape(1, -1)
    print("scaler.mean_:", scaler.mean_.tolist())
    print("probability at scaler.mean_:", float(model.predict_proba(X_mean)[0,1]))
else:
    print("No scaler.mean_ available to test neutral vector.")