# inspect_model_debug.py
import joblib
import numpy as np
import pandas as pd
import MetaTrader5 as mt5
from live_bot import fetch_bars, compute_features

# load data & features
mt5.initialize()
df = fetch_bars('XAUUSD', mt5.TIMEFRAME_M5, 500)
X_df = compute_features(df)
mt5.shutdown()

# load wrapper
m = joblib.load('models/xgboost_model.joblib')
features = m.get('features') if isinstance(m, dict) else None
scaler = m.get('scaler') if isinstance(m, dict) else None
model = m.get('model') if isinstance(m, dict) else m

# align to expected features
if features:
    for c in features:
        if c not in X_df.columns:
            X_df[c] = 0.0
    X_df = X_df[features].copy()

print("features_order:", features)
print("X values:", X_df.iloc[0].to_dict())

# z-scores relative to scaler (if present)
if scaler is not None and hasattr(scaler, "mean_") and hasattr(scaler, "scale_"):
    mean = np.asarray(getattr(scaler, "mean_"))
    scale = np.asarray(getattr(scaler, "scale_"))
    z = (X_df.values - mean) / scale
    print("z-scores:", dict(zip(features, z[0].tolist())))
else:
    print("no scaler present or scaler missing mean_/scale_")

# try to expose feature importances from underlying estimator
base_est = None
if hasattr(model, "base_estimator_"):
    base_est = model.base_estimator_
elif hasattr(model, "calibrated_classifiers_"):
    try:
        base_est = model.calibrated_classifiers_[0].base_estimator
    except Exception:
        base_est = None
elif hasattr(model, "feature_importances_"):
    base_est = model

if base_est is not None and hasattr(base_est, "feature_importances_"):
    print("feature_importances:", list(getattr(base_est, "feature_importances_")))
else:
    print("no feature_importances_ available on the wrapped estimator")

# show final scaled vector that will be passed to predict_proba
if scaler is not None:
    try:
        X_scaled = scaler.transform(X_df)
    except Exception:
        X_scaled = X_df.values
else:
    X_scaled = X_df.values

print("X_scaled:", X_scaled.tolist())

prob = model.predict_proba(X_scaled)[0, 1]
print("predicted probability:", prob)