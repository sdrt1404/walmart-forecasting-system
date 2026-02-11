import streamlit as st
import streamlit as st
from PIL import Image
import os



st.set_page_config(
    page_title="Walmart Forecasting System",
    layout="wide"
)

# ---- Load Image ----
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
image_path = os.path.join(BASE_DIR, "image.jpg")

image = Image.open(image_path)

st.image(image, use_container_width=True)


# ---- Sidebar ----
st.sidebar.title("Navigation")
st.sidebar.markdown("""
### Project Modules:
- 📊 EDA
- 📈 Forecasting
- 🎯 Recommendations
""")

st.sidebar.markdown("---")
st.sidebar.info("Developed as a Data Science Final Project")

# ---- Main Page ----
st.title("🛒 Walmart Sales Forecasting & Strategic Recommendation System")

st.markdown("""
## About Walmart

Walmart is one of the largest multinational retail corporations in the world, 
operating thousands of stores across multiple regions.

The company manages:
- Large-scale weekly sales
- Seasonal demand fluctuations
- Holiday-driven spikes
- Regional economic impact factors

---

## Project Objective

This system aims to:

- Forecast weekly sales using Machine Learning
- Identify store performance clusters
- Provide strategic recommendations
- Deliver explainable AI insights (SHAP)

---

## Technical Stack

- XGBoost (Time Series Forecasting)
- SHAP (Model Explainability)
- KMeans (Store Segmentation)
- FastAPI (Backend)
- Streamlit (Frontend)
""")

st.success("Use the sidebar to navigate between modules.")
