# scripts/auditor_dashboard.py
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

st.set_page_config(page_title="Auditor Dashboard", layout="wide")

# Load model
model = joblib.load("models/fraud_detection_model.pkl")

# Title
st.title("📊 Government Budget Auditor Dashboard")

# Upload transactions file
uploaded_file = st.file_uploader("Upload Transactions CSV", type="csv")

if uploaded_file:
    data = pd.read_csv(uploaded_file)
    st.write("### Raw Data", data.head())

    # Predict anomalies
    predictions = model.predict(data.drop(columns=["transaction_id", "timestamp"]))
    data["is_anomaly"] = predictions

    # Show anomalies
    anomalies = data[data["is_anomaly"] == -1]
    st.write("### 🚨 Detected Anomalies", anomalies)

    # Plot spending trends
    fig, ax = plt.subplots()
    data.groupby("timestamp")["amount"].sum().plot(ax=ax)
    ax.set_title("Spending Over Time")
    st.pyplot(fig)
