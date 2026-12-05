import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

# Load cleaned dataset
df = pd.read_csv("data/nepal_air_quality_weather.csv")
df["time"] = pd.to_datetime(df["time"])
df = df.sort_values(["city", "time"]).reset_index(drop=True)

# Create lag features & 24-hour-ahead target INSIDE each city
grouped = df.groupby("city")["pm2_5"]

df["pm25_lag_1"] = grouped.shift(1)
df["pm25_lag_3"] = grouped.shift(3)
df["pm25_lag_24"] = grouped.shift(24)
df["pm25_roll_mean_24"] = grouped.transform(lambda s: s.rolling(24).mean())

# Target: PM2.5 concentration 24 hours AFTER the current time
df["target_pm25_24h"] = grouped.shift(-24)

# Drop rows where lags or future target are empty (first 24h & last 24h per city)
model_df = df.dropna(
    subset=["pm25_lag_1", "pm25_lag_3", "pm25_lag_24", "pm25_roll_mean_24", "target_pm25_24h"]
).reset_index(drop=True)

# Chronological Train / Test Split (Train: 2023-2025, Test: 2026)
split_date = "2026-01-01"
train_df = model_df[model_df["time"] < split_date].copy()
test_df = model_df[model_df["time"] >= split_date].copy()

print(f"Training rows (before {split_date}): {len(train_df):,}")
print(f"Testing rows  (from {split_date}):   {len(test_df):,}")

feature_cols = [
    "pm2_5",
    "pm25_lag_1",
    "pm25_lag_3",
    "pm25_lag_24",
    "pm25_roll_mean_24",
    "hour",
    "month",
    "city",
]

X_train, y_train = train_df[feature_cols], train_df["target_pm25_24h"]
X_test, y_test = test_df[feature_cols], test_df["target_pm25_24h"]

# 4. Persistence Baseline: predicts future PM2.5 == current PM2.5
baseline_preds = test_df["pm2_5"]
baseline_mae = mean_absolute_error(y_test, baseline_preds)
baseline_rmse = np.sqrt(mean_squared_error(y_test, baseline_preds))

# Build & Train XGBoost Pipeline (automatically converts 'city' text into numbers)
preprocessor = ColumnTransformer(
    transformers=[("city_ohe", OneHotEncoder(handle_unknown="ignore"), ["city"])],
    remainder="passthrough",
)

xgb_pipeline = Pipeline(
    steps=[
        ("prep", preprocessor),
        (
            "model",
            XGBRegressor(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ]
)

print("\nTraining XGBoost model...")
xgb_pipeline.fit(X_train, y_train)

# Evaluate XGBoost on unseen 2026 data
xgb_preds = xgb_pipeline.predict(X_test)
xgb_mae = mean_absolute_error(y_test, xgb_preds)
xgb_rmse = np.sqrt(mean_squared_error(y_test, xgb_preds))

print("\n--- MODEL EVALUATION ON UNSEEN 2026 DATA ---")
print(f"Persistence Baseline -> MAE: {baseline_mae:.2f} | RMSE: {baseline_rmse:.2f}")
print(f"XGBoost Regressor    -> MAE: {xgb_mae:.2f} | RMSE: {xgb_rmse:.2f}")

beats_baseline = (xgb_mae < baseline_mae) and (xgb_rmse < baseline_rmse)
print(f"Did XGBoost beat the baseline? {'YES!' if beats_baseline else 'NO'}")

# Save model, metrics, and test predictions for Day 3 Streamlit Dashboard
joblib.dump(xgb_pipeline, "models/xgb_pm25_model.joblib")

metrics = {
    "split_date": split_date,
    "train_rows": int(len(train_df)),
    "test_rows": int(len(test_df)),
    "baseline_mae": round(float(baseline_mae), 2),
    "baseline_rmse": round(float(baseline_rmse), 2),
    "xgb_mae": round(float(xgb_mae), 2),
    "xgb_rmse": round(float(xgb_rmse), 2),
    "beats_baseline": bool(beats_baseline),
}
with open("models/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

# Save sample of test predictions so dashboard can chart actual vs predicted
test_results = test_df[["time", "city", "pm2_5", "target_pm25_24h"]].copy()
test_results["baseline_pred"] = baseline_preds.values
test_results["xgb_pred"] = xgb_preds
test_results.to_csv("models/test_predictions.csv", index=False)

print("\nSaved trained model and results into models/ folder!")