import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import shap
import os
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

st.set_page_config(layout="wide")

st.title("📈 Model Performance & Explainability")

# ------------------------------
# LOAD DATA & MODEL
# ------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
processed_path = os.path.join(BASE_DIR, "data", "processed_data.csv")
model_path = os.path.join(BASE_DIR, "models", "xgb_model.pkl")

df = pd.read_csv(processed_path)
df['Date'] = pd.to_datetime(df['Date'])

model = joblib.load(model_path)

# ------------------------------
# FEATURES
# ------------------------------

FEATURES = [
    'lag_1','lag_2','lag_4',
    'rolling_mean_4','rolling_std_4',
    'month','week','year',
    'Holiday_Flag',
    'holiday_lag_interaction',
    'Temperature','temp_deviation',
    'Fuel_Price','CPI','Unemployment'
]

# ------------------------------
# TRAIN / TEST SPLIT
# ------------------------------

split_date = df['Date'].quantile(0.8)

train = df[df['Date'] <= split_date]
test = df[df['Date'] > split_date]

X_test = test[FEATURES]
y_test = test['Weekly_Sales']

pred = model.predict(X_test)

# ------------------------------
# MODEL METRICS
# ------------------------------

mae = mean_absolute_error(y_test, pred)
rmse = np.sqrt(mean_squared_error(y_test, pred))
mean_sales = y_test.mean()
relative_error = (mae / mean_sales) * 100

# ------------------------------
# BASELINE (Naive Forecast)
# ------------------------------

baseline_pred = X_test['lag_1']

baseline_mae = mean_absolute_error(y_test, baseline_pred)
baseline_rmse = np.sqrt(mean_squared_error(y_test, baseline_pred))

improvement = ((baseline_mae - mae) / baseline_mae) * 100

# ------------------------------
# MODEL DESCRIPTION
# ------------------------------

st.markdown("""
## Model Overview

The forecasting system is based on **XGBoost**, a gradient boosting regression algorithm.

The model incorporates:
- Lag features (autoregressive structure)
- Rolling statistics (local trend & volatility)
- Holiday interaction terms
- Macroeconomic indicators

This allows the model to capture nonlinear temporal dependencies.
""")

# ------------------------------
# METRICS DISPLAY
# ------------------------------

st.markdown("## Evaluation Metrics")

col1, col2, col3 = st.columns(3)
col1.metric("MAE", f"{mae:,.0f}")
col2.metric("RMSE", f"{rmse:,.0f}")
col3.metric("Relative MAE (%)", f"{relative_error:.2f}%")

st.markdown("""
Relative MAE below 5% indicates strong predictive performance
for weekly retail forecasting.
""")

# ------------------------------
# BASELINE SECTION
# ------------------------------

st.markdown("## Baseline Comparison")

st.markdown("""
### What is the Baseline?

The baseline model uses a **naive forecasting strategy**, 
where next week's sales are assumed to be equal to last week's sales (lag_1).

This represents a persistence model and serves as a minimal benchmark.
""")

col1, col2, col3 = st.columns(3)
col1.metric("Baseline MAE", f"{baseline_mae:,.0f}")
col2.metric("XGBoost MAE", f"{mae:,.0f}")
col3.metric("Improvement (%)", f"{improvement:.2f}%")

st.markdown("""
The improvement percentage shows how much better the XGBoost model performs
compared to a naive persistence model.

A positive improvement confirms that the model extracts meaningful predictive structure beyond simple inertia.
""")

# ------------------------------
# ACTUAL VS PREDICTED
# ------------------------------

st.markdown("## Actual vs Predicted")

fig, ax = plt.subplots(figsize=(12,5))
ax.plot(y_test.values[:200], label="Actual")
ax.plot(pred[:200], label="Predicted")
ax.legend()
st.pyplot(fig)

st.markdown("""
The model closely follows observed sales dynamics, capturing seasonal peaks and baseline demand shifts.
""")

# ------------------------------
# SHAP ANALYSIS
# ------------------------------

st.markdown("## SHAP Feature Importance")

explainer = shap.TreeExplainer(model)
sample = X_test.sample(min(500, len(X_test)), random_state=42)
shap_values = explainer.shap_values(sample)

fig_shap = plt.figure()
shap.summary_plot(shap_values, sample, plot_type="bar", show=False)
st.pyplot(fig_shap)

st.markdown("""
SHAP analysis confirms that short-term historical features 
(rolling mean and lag variables) dominate forecasting behavior,
indicating strong autoregressive structure in sales data.
""")
