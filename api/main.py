from fastapi import FastAPI
import pandas as pd
import joblib
import os
import numpy as np
from datetime import timedelta

from utils.recommender import generate_recommendation

app = FastAPI(title="Walmart Forecasting & Recommendation API")

# --------------------------------------------------
# BASE DIRECTORY
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

data_path = os.path.join(BASE_DIR, "data", "store_clusters.csv")
model_path = os.path.join(BASE_DIR, "models", "xgb_model.pkl")
processed_data_path = os.path.join(BASE_DIR, "data", "processed_data.csv")

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

store_df = pd.read_csv(data_path)
model = joblib.load(model_path)

processed_df = pd.read_csv(processed_data_path)
processed_df['Date'] = pd.to_datetime(processed_df['Date'])

# --------------------------------------------------
# FEATURES USED IN TRAINING
# --------------------------------------------------

FEATURES = [
    'lag_1','lag_2','lag_4',
    'rolling_mean_4','rolling_std_4',
    'month','week','year',
    'Holiday_Flag',
    'holiday_lag_interaction',
    'Temperature','temp_deviation',
    'Fuel_Price','CPI','Unemployment'
]

# --------------------------------------------------
# ROOT
# --------------------------------------------------

@app.get("/")
def root():
    return {"message": "Walmart Forecasting & Recommendation API is running."}

# --------------------------------------------------
# RECOMMENDATION
# --------------------------------------------------

@app.get("/recommend/{store_id}")
def recommend(store_id: int):
    return generate_recommendation(store_id, store_df)

# --------------------------------------------------
# SINGLE STEP FORECAST
# --------------------------------------------------

@app.get("/predict/{store_id}")
def predict(store_id: int):

    store_data = processed_df[processed_df['Store'] == store_id]

    if store_data.empty:
        return {"error": "Store not found"}

    latest = store_data.sort_values("Date").iloc[-1:]

    X = latest[FEATURES]
    prediction = model.predict(X)[0]

    return {
        "store_id": int(store_id),
        "predicted_next_week_sales": float(prediction)
    }

# --------------------------------------------------
# MULTI-STEP FORECAST
# --------------------------------------------------

@app.get("/predict_range/{store_id}")
def predict_range(store_id: int, weeks: int = 8):

    store_data = processed_df[processed_df['Store'] == store_id].sort_values("Date")

    if store_data.empty:
        return {"error": "Store not found"}

    current_row = store_data.iloc[-1:].copy()
    predictions = []

    for _ in range(weeks):

        X = current_row[FEATURES]
        pred = model.predict(X)[0]

        next_date = current_row['Date'].values[0] + np.timedelta64(7, 'D')
        next_date = pd.to_datetime(next_date)

        predictions.append({
            "date": str(next_date.date()),
            "predicted_sales": float(pred)
        })

        # ---- Update lag features ----
        lag1 = pred
        lag2 = current_row['lag_1'].values[0]
        lag4 = current_row['lag_2'].values[0]

        current_row['lag_4'] = lag4
        current_row['lag_2'] = lag2
        current_row['lag_1'] = lag1

        # rolling mean & std
        rolling_values = [lag1, lag2, lag4]
        current_row['rolling_mean_4'] = np.mean(rolling_values)
        current_row['rolling_std_4'] = np.std(rolling_values)

        # update date features
        current_row['Date'] = next_date
        current_row['month'] = next_date.month
        current_row['week'] = next_date.isocalendar().week
        current_row['year'] = next_date.year

        # holiday interaction update
        current_row['holiday_lag_interaction'] = (
            current_row['Holiday_Flag'] * current_row['lag_1']
        )

    return {
        "store_id": int(store_id),
        "forecast_horizon_weeks": int(weeks),
        "predictions": predictions
    }
