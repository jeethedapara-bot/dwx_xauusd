import joblib
import MetaTrader5 as mt5
from live_bot import fetch_bars, compute_features, load_model_and_preprocessor

mt5.initialize()
df = fetch_bars('XAUUSD', mt5.TIMEFRAME_M5, 500)
X_df = compute_features(df)

model, scaler, features_order = load_model_and_preprocessor('models/xgboost_model.joblib')

print("features_order (model expects):", features_order)
# Align runtime features to expected order (fill missing with 0)
if features_order:
    for c in features_order:
        if c not in X_df.columns:
            X_df[c] = 0.0
    X_df = X_df[features_order].copy()

print("X_df columns:", list(X_df.columns))
print("X_df values:", X_df.iloc[0].to_dict())

# Apply scaler if present
if scaler is not None:
    try:
        # if scaler has feature_names_in_ the code in live_bot already handles it
        X_scaled = scaler.transform(X_df if hasattr(scaler, 'feature_names_in_') else X_df.values)
    except Exception as e:
        print("Scaler.transform failed:", e)
        X_scaled = X_df.values
else:
    X_scaled = X_df.values

print("X_scaled:", X_scaled.tolist())

prob = model.predict_proba(X_scaled)[0, 1]
print("predicted probability:", prob)

mt5.shutdown()