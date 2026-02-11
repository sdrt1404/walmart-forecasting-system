import streamlit as st

st.set_page_config(layout="wide")

st.title("🏗 System Architecture")

st.markdown("""
## End-to-End System Pipeline

This project is structured as a production-style data science system,
not just a standalone notebook.

The architecture consists of five layers:
""")

st.markdown("""
### 1️⃣ Data Layer
- Raw Walmart weekly sales dataset
- Store-level macroeconomic indicators
- Holiday information

---

### 2️⃣ Feature Engineering Layer
- Lag features (lag_1, lag_2, lag_4)
- Rolling statistics (mean & volatility)
- Holiday interaction features
- Temperature deviation
- Time-based features (week, month, year)

This layer transforms raw data into structured predictive signals.

---

### 3️⃣ Modeling Layer
- XGBoost regression model
- Recursive multi-step forecasting
- Model evaluation via MAE and RMSE
- SHAP explainability analysis

The model captures nonlinear temporal dependencies and seasonal behavior.

---

### 4️⃣ API Layer (FastAPI)
- `/predict/{store_id}`
- `/predict_range/{store_id}`
- `/recommend/{store_id}`

The backend exposes forecasting and recommendation services via REST endpoints.

---

### 5️⃣ Frontend Layer (Streamlit)
- Multi-page dashboard
- Interactive EDA
- Forecast visualization
- Cluster-based recommendation view
- Model performance monitoring
""")

st.markdown("---")

st.markdown("## Data Flow Diagram")

st.markdown("""
            Raw Data\n
            ↓\n
            Feature Engineering\n
            ↓\n
            XGBoost Model\n
            ↓\n
            FastAPI Backend\n
            ↓\n
            Streamlit Dashboard\n
            ↓\n
            User Interaction""")

st.markdown("---")

st.markdown("""
## Deployment Logic

The system runs as two concurrent services:

- FastAPI (Model Serving Layer)
- Streamlit (User Interface Layer)

Both operate locally but can be deployed to cloud infrastructure.

This architecture separates:
- Modeling logic
- Business logic
- Presentation layer

which follows modern production standards.
""")

st.success("This architecture design ensures scalability and modularity.")
