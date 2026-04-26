import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# ---------------- CONFIG ----------------
st.set_page_config(
    page_title="Financial Market Prediction System",
    layout="wide",
    page_icon="📊"
)

st.title("📊 Financial Market Prediction System")
st.markdown("Predict stock prices using Machine Learning and historical data.")

# ---------------- SIDEBAR ----------------
st.sidebar.header("⚙️ Settings")

ticker = st.sidebar.text_input("Stock Symbol", "RELIANCE.NS")
start_date = st.sidebar.date_input("Start Date", pd.to_datetime("2018-01-01"))
end_date = st.sidebar.date_input("End Date", pd.to_datetime("2024-01-01"))

run_btn = st.sidebar.button("🔄 Refresh Data")

# ---------------- FUNCTION ----------------
@st.cache_data
def load_data(ticker, start, end):
    df = yf.download(ticker, start=start, end=end)
    return df

# ---------------- MAIN ----------------
st.info("📌 App loads automatically. Change inputs in sidebar and click Refresh if needed.")

df = load_data(ticker, start_date, end_date)

# ERROR CHECK
if df.empty:
    st.error("❌ No data found. Try valid symbol like RELIANCE.NS or AAPL")
    st.stop()

df.reset_index(inplace=True)

# ---------------- DATA OVERVIEW ----------------
st.subheader("📄 Data Overview")

col1, col2 = st.columns(2)

with col1:
    st.metric("Total Records", len(df))

with col2:
    st.metric("Latest Close Price", f"${df['Close'].iloc[-1]:.2f}")

st.dataframe(df.tail())

# ---------------- GRAPH ----------------
st.subheader("📈 Historical Price Trend")

fig1, ax1 = plt.subplots(figsize=(12, 5))
ax1.plot(df['Date'], df['Close'])
ax1.set_xlabel("Date")
ax1.set_ylabel("Price")
ax1.grid(True)

st.pyplot(fig1)

# ---------------- PREPROCESS ----------------
data = df[['Close']].dropna()

if len(data) < 60:
    st.error("❌ Not enough data (minimum 60 days required)")
    st.stop()

scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(data)

# ---------------- DATASET ----------------
X, y = [], []

for i in range(60, len(scaled_data)):
    X.append(scaled_data[i-60:i])
    y.append(scaled_data[i])

X, y = np.array(X), np.array(y)
X = X.reshape(X.shape[0], X.shape[1])

# SPLIT
split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

dates = df['Date'][split+60:].reset_index(drop=True)

# ---------------- MODEL ----------------
st.subheader("🤖 Model Training & Evaluation")

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

y_test_actual = scaler.inverse_transform(y_test)
y_pred_actual = scaler.inverse_transform(y_pred)

rmse = np.sqrt(mean_squared_error(y_test_actual, y_pred_actual))
accuracy = 100 - (rmse / np.mean(y_test_actual) * 100)

col1, col2 = st.columns(2)

with col1:
    st.metric("RMSE", f"{rmse:.2f}")

with col2:
    st.metric("Approx Accuracy", f"{accuracy:.2f}%")

# ---------------- PLOT ----------------
st.subheader("📊 Actual vs Predicted")

fig2, ax2 = plt.subplots(figsize=(12, 5))
ax2.plot(dates, y_test_actual, label="Actual")
ax2.plot(dates, y_pred_actual, linestyle='dashed', label="Predicted")
ax2.legend()
ax2.grid(True)

st.pyplot(fig2)

# ---------------- NEXT DAY ----------------
st.subheader("🔮 Next Day Prediction")

last_60 = scaled_data[-60:].reshape(1, -1)
pred = model.predict(last_60)
price = scaler.inverse_transform(pred)

st.success(f"📌 Predicted Next Closing Price: ${price[0][0]:.2f}")

st.info("⚠️ Note: Predictions are based on historical data and may not reflect real market behavior.")