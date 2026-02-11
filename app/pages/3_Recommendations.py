import streamlit as st
import requests

st.title("🎯 Store Strategic Recommendations")

API_URL = "http://127.0.0.1:8001"

store_id = st.sidebar.number_input("Select Store ID", min_value=1, max_value=45, value=1)

# ---- Cluster Descriptions ----

st.markdown("## Cluster Profiles")

st.markdown("""
### 🟢 Cluster 2 — High-Performance Growth Stores

**Characteristics:**
- Highest average weekly sales
- Strong positive growth trend
- Moderate volatility
- Good response to holiday effects

**Business Strategy:**
- Increase inventory capacity
- Invest in marketing and promotions
- Expand product assortment
- Use as benchmark for other stores
""")

st.markdown("---")

st.markdown("""
### 🟡 Cluster 0 — Holiday-Sensitive Stores

**Characteristics:**
- Medium sales level
- Highest volatility
- Strong response to holiday events

**Business Strategy:**
- Optimize seasonal campaigns
- Adjust inventory before holidays
- Improve demand planning
- Focus on promotional timing
""")

st.markdown("---")

st.markdown("""
### 🔵 Cluster 1 — Stable Low-Volume Stores

**Characteristics:**
- Lowest average sales
- Stable performance
- Weak response to holidays
- Moderate growth trend

**Business Strategy:**
- Test local marketing initiatives
- Apply best practices from high-performing stores
- Analyze regional economic conditions
- Improve assortment efficiency
""")

st.markdown("---")

# ---- Dynamic Recommendation ----

st.markdown("## Recommendation for Selected Store")

if st.button("Get Recommendation"):

    response = requests.get(f"{API_URL}/recommend/{store_id}")

    if response.status_code == 200:
        data = response.json()

        cluster = data['cluster']

        st.success(f"Store {store_id} belongs to Cluster {cluster}")

        st.markdown("### Strategic Action Plan")
        st.write(data['recommendation'])

    else:
        st.error("Error retrieving recommendation. Make sure API is running.")
