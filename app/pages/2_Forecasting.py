import streamlit as st
import requests
import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np

st.set_page_config(layout="wide")

st.title("📈 Sales Forecasting")

API_URL = "http://127.0.0.1:8001"

# ------------------------------
# SIDEBAR CONTROLS
# ------------------------------

st.sidebar.header("Forecast Settings")

store_id = st.sidebar.number_input(
    "Select Store ID",
    min_value=1,
    max_value=45,
    value=1
)

weeks = st.sidebar.slider(
    "Forecast Horizon (weeks)",
    min_value=1,
    max_value=16,
    value=8
)

# ------------------------------
# LOAD HISTORICAL DATA
# ------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
processed_path = os.path.join(BASE_DIR, "data", "processed_data.csv")

df = pd.read_csv(processed_path)
df['Date'] = pd.to_datetime(df['Date'])

store_history = df[df['Store'] == store_id].sort_values("Date")

# ------------------------------
# GENERATE FORECAST
# ------------------------------

if st.button("Generate Forecast"):

    try:
        response = requests.get(
            f"{API_URL}/predict_range/{store_id}?weeks={weeks}"
        )

        if response.status_code == 200:

            data = response.json()
            predictions = pd.DataFrame(data['predictions'])
            predictions['date'] = pd.to_datetime(predictions['date'])

            # ------------------------------
            # CONFIDENCE BAND (RMSE-based)
            # ------------------------------

            rmse_estimate = 68105  # Можно позже сделать динамическим
            upper = predictions['predicted_sales'] + rmse_estimate
            lower = predictions['predicted_sales'] - rmse_estimate

            # ------------------------------
            # PLOT
            # ------------------------------

            fig, ax = plt.subplots(figsize=(12,6))

            # Historical (last 30 points)
            history = store_history.tail(30)

            ax.plot(history['Date'],
                    history['Weekly_Sales'],
                    label="Historical",
                    linewidth=2)

            # Forecast
            ax.plot(predictions['date'],
                    predictions['predicted_sales'],
                    label="Forecast",
                    marker='o')

            # Confidence band
            ax.fill_between(predictions['date'],
                            lower,
                            upper,
                            alpha=0.2,
                            label="Confidence Interval")

            ax.set_title(f"Store {store_id} Sales Forecast")
            ax.set_xlabel("Date")
            ax.set_ylabel("Weekly Sales")
            ax.legend()

            st.pyplot(fig)

            st.markdown("""
            ### Interpretation

            - Forecast is generated using recursive multi-step prediction.
            - Confidence band approximates uncertainty using RMSE.
            - Prediction uncertainty increases with horizon length.
            """)

        else:
            st.error("API returned an error.")

    except requests.exceptions.ConnectionError:
        st.error("Cannot connect to FastAPI. Make sure backend is running on port 8001.")
