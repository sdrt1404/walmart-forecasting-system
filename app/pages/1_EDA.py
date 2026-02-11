import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

st.set_page_config(layout="wide")

st.title("📊 Exploratory Data Analysis")

# ------------------------------
# LOAD DATA
# ------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_path = os.path.join(BASE_DIR, "../data", "Walmart.csv")

df = pd.read_csv(data_path)
df['Date'] = pd.to_datetime(df['Date'], format="%d-%m-%Y")

# ------------------------------
# DATASET DESCRIPTION
# ------------------------------

st.markdown("## Dataset Description")

st.markdown("""
The Walmart dataset contains weekly sales data for multiple retail stores,
along with macroeconomic and environmental variables.

Each row represents one store-week observation.
""")

# ------------------------------
# FEATURE DESCRIPTION
# ------------------------------

st.markdown("## Feature Description")

st.markdown("""
### Store
Unique identifier of a retail store.

### Date
Week-ending date of observation.

### Weekly_Sales
Total weekly sales revenue for a given store.

### Holiday_Flag
Binary indicator:
- 1 → Holiday week
- 0 → Non-holiday week

### Temperature
Average weekly temperature in the region.

### Fuel_Price
Average weekly fuel price.

### CPI
Consumer Price Index — reflects inflation level.

### Unemployment
Regional unemployment rate.
""")

# ------------------------------
# BASIC INFO
# ------------------------------

st.markdown("## Dataset Dimensions")
col1, col2 = st.columns(2)
col1.metric("Rows", df.shape[0])
col2.metric("Columns", df.shape[1])

st.markdown("## Data Types")
st.write(df.dtypes)

st.markdown("## Missing Values")
st.write(df.isnull().sum())

st.markdown("## Summary Statistics")
st.write(df.describe())

# ------------------------------
# DISTRIBUTION
# ------------------------------

st.markdown("## Weekly Sales Distribution")

fig_dist, ax_dist = plt.subplots(figsize=(8,5))
sns.histplot(df['Weekly_Sales'], bins=50, kde=True, ax=ax_dist)
st.pyplot(fig_dist)

st.markdown("""
Weekly sales distribution shows:
- Right-skewed distribution
- Presence of high-value outliers
- Majority of sales concentrated within mid-range values
""")

# ------------------------------
# CORRELATION MATRIX
# ------------------------------

st.markdown("## Correlation Matrix")

corr = df[['Weekly_Sales','Temperature','Fuel_Price','CPI','Unemployment']].corr()

fig_corr, ax_corr = plt.subplots(figsize=(8,6))
sns.heatmap(corr, annot=True, cmap="coolwarm", ax=ax_corr)
st.pyplot(fig_corr)

st.markdown("""
Correlation analysis shows weak linear relationships between sales and macroeconomic variables.

Sales appear to be primarily driven by temporal dynamics rather than direct economic indicators.
""")

# ------------------------------
# HOLIDAY ANALYSIS
# ------------------------------

st.markdown("## Holiday Impact Analysis")

fig_holiday, ax_holiday = plt.subplots(figsize=(8,5))
sns.boxplot(x='Holiday_Flag', y='Weekly_Sales', data=df, ax=ax_holiday)
st.pyplot(fig_holiday)

st.markdown("""
Holiday weeks demonstrate slightly higher median sales and increased volatility.

Holiday periods introduce additional variability and occasional extreme spikes.
""")

# ------------------------------
# STORE LEVEL ANALYSIS
# ------------------------------

st.markdown("## Store-Level Sales Dynamics")

store_id = st.selectbox("Select Store for Analysis", df['Store'].unique())

store_data = df[df['Store'] == store_id].sort_values('Date')

fig_store, ax_store = plt.subplots(figsize=(12,5))
ax_store.plot(store_data['Date'], store_data['Weekly_Sales'])
ax_store.set_title(f"Store {store_id} Sales Over Time")
st.pyplot(fig_store)

st.markdown("""
Individual store dynamics reveal:
- Seasonal peaks
- Recurrent yearly patterns
- Stable baseline demand with temporary spikes
""")

# ------------------------------
# AGGREGATE SALES
# ------------------------------

st.markdown("## Total Weekly Sales Over Time")

weekly_total = df.groupby('Date')['Weekly_Sales'].sum()

fig_total, ax_total = plt.subplots(figsize=(12,5))
ax_total.plot(weekly_total)
ax_total.set_title("Aggregate Weekly Sales")
st.pyplot(fig_total)

st.markdown("""
Aggregate sales exhibit strong seasonal spikes, particularly during Q4 periods.

The system demonstrates temporal inertia and recurring yearly patterns.
""")
