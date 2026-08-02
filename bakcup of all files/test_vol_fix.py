# test_vol_fix.py
import joblib
import MetaTrader5 as mt5
from live_bot import fetch_bars, compute_features, load_model_and_preprocessor
import numpy as np

mt5.initialize()
df = fetch_bars('XAUUSD', mt5.TIMEFRAME_M5, 500)
X_df = compute_features(df)
mt5.shutdown()

# load wrapper
wrapper = joblib.load('models/xgboost_model.joblib')
model, scaler, features_order = load_model_and_preprocessor('models/xgboost_model.joblib')

print("model expects:", features_order)
# align
if features_order:
    for c in features_order:
        if c not in X_df.columns:
            X_df[c] = 0.0
    X_df = X_df[features_order].copy()

print("Original X values:", X_df.iloc[0].to_dict())

# If scaler present, get training mean for vol_10 and replace vol_10 with training mean
if scaler is not None and hasattr(scaler, "feature_names_in_"):
    fnames = list(getattr(scaler, "feature_names_in_"))
    mean = np.asarray(getattr(scaler, "mean_"))
    if 'vol_10' in fnames:
        idx = fnames.index('vol_10')
        print("Replacing vol_10 with training mean (to test effect).")
        X_df.iloc[0, idx] = mean[idx]

# scale & predict
if scaler is not None:
    try:
        X_scaled = scaler.transform(X_df)
    except Exception as e:
        print("Scaler.transform failed:", e)
        X_scaled = X_df.values
else:
    X_scaled = X_df.values

print("X_scaled:", X_scaled.tolist())
prob = model.predict_proba(X_scaled)[0, 1]
print("predicted probability after vol_10->mean:", prob)