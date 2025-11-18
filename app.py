import streamlit as st
import pandas as pd
import numpy as np
import re
import os
from sklearn.ensemble import IsolationForest

# =====================
# Streamlit App Config
# =====================
st.set_page_config(page_title="Government Budget Forecasting", layout="centered")

# =====================
# Session State Init
# =====================
if "step" not in st.session_state:
    st.session_state.step = 0  # 0=login/signup, 1=file upload, 2=forecast
if "username" not in st.session_state:
    st.session_state.username = None
if "role" not in st.session_state:
    st.session_state.role = None
if "uploaded_file" not in st.session_state:
    st.session_state.uploaded_file = None
if "raw_df" not in st.session_state:
    st.session_state.raw_df = None

# =====================
# Users file
# =====================
USERS_FILE = "users.csv"

# Create users.csv if it doesn't exist
if not os.path.exists(USERS_FILE):
    pd.DataFrame(columns=["username", "password", "role"]).to_csv(USERS_FILE, index=False)

# Load users
def load_users():
    try:
        df = pd.read_csv(USERS_FILE)
        if "role" not in df.columns:
            df["role"] = ""
        return df
    except pd.errors.ParserError:
        pd.DataFrame(columns=["username", "password", "role"]).to_csv(USERS_FILE, index=False)
        return pd.DataFrame(columns=["username", "password", "role"])

# Save new user
def save_user(username, password, role):
    users = load_users()
    if username in users["username"].values:
        return False
    new_user = pd.DataFrame({"username": [username], "password": [password], "role": [role]})
    new_user.to_csv(USERS_FILE, mode="a", header=False, index=False)
    return True

# =====================
# Alert System (General)
# =====================
alerts = []

def create_alert(category, anomaly_count):
    """Store alert in session for in-app display; can be extended for email/push later"""
    alerts.append({"category": category, "anomalies": anomaly_count})

# =====================
# PAGE 0: LOGIN / SIGNUP
# =====================
if st.session_state.step == 0:
    st.title("🔒 Government Budget Forecasting & Anomaly Detection")
    choice = st.radio("Choose Action", ["Login", "Signup"])
    users = load_users()

    # --- SIGNUP ---
    if choice == "Signup":
        st.subheader("🧾 Create a New Account")
        new_username = st.text_input("Enter Username or Email", key="signup_user")
        new_password = st.text_input("Enter Password", type="password", key="signup_pass")
        confirm_password = st.text_input("Confirm Password", type="password", key="signup_confirm")
        new_role = st.selectbox("Select Role", ["Citizen", "Analyst", "Auditor"], key="signup_role")
        if st.button("Create Account"):
            if not new_username or not new_password:
                st.error("❌ Please fill all fields.")
            elif new_password != confirm_password:
                st.error("❌ Passwords do not match.")
            else:
                success = save_user(new_username, new_password, new_role)
                if success:
                    st.success(f"✅ Account created successfully! You can now login as **{new_role}**.")
                else:
                    st.error("❌ Username already exists. Choose another username.")

    # --- LOGIN ---
    elif choice == "Login":
        st.subheader("🔑 Login to Your Account")
        username = st.text_input("Enter Username or Email", key="login_user")
        password = st.text_input("Enter Password", type="password", key="login_pass")
        selected_role = st.selectbox("Select Role", ["Citizen", "Analyst", "Auditor"], key="login_role")
        if st.button("Login"):
            if username in users["username"].values:
                user_row = users[users["username"] == username].iloc[0]
                stored_password = user_row["password"]
                stored_role = user_row["role"]
                if password != stored_password:
                    st.error("❌ Incorrect password.")
                elif selected_role != stored_role:
                    st.error(f"🚫 Role mismatch. You signed up as **{stored_role}**, not {selected_role}.")
                else:
                    st.session_state.username = username
                    st.session_state.role = stored_role
                    st.session_state.step = 1
                    st.success(f"✅ Welcome {username}! Logged in as **{stored_role}**.")
                    st.rerun()
            else:
                st.error("❌ Username not found. Please sign up first.")

# =====================
# PAGE 1: FILE UPLOAD
# =====================
elif st.session_state.step == 1:
    st.title(f"Welcome, {st.session_state.username} ({st.session_state.role})! 👋")
    st.subheader("Step 1: Upload your Budget CSV file")
    uploaded_file = st.file_uploader("📂 Upload Budget CSV", type=["csv"])
    if uploaded_file is not None:
        try:
            raw_df = pd.read_csv(uploaded_file)
            st.session_state.uploaded_file = uploaded_file
            st.session_state.raw_df = raw_df
            st.success("✅ File uploaded successfully!")
            if st.button("Proceed to Forecasting"):
                st.session_state.step = 2
                st.stop()
        except Exception as e:
            st.error(f"❌ Error loading file: {e}")
    else:
        st.info("👆 Please upload a CSV file to continue.")
    if st.button("🔒 Logout"):
        st.session_state.clear()
        st.rerun()

# =====================
# PAGE 2: FORECASTING & ANOMALY DETECTION
# =====================
elif st.session_state.step == 2:
    st.title(f"Forecasting & Anomaly Detection for {st.session_state.role}")
    raw_df = st.session_state.raw_df
    role = st.session_state.role

    st.subheader("📄 Uploaded Data Preview")
    st.dataframe(raw_df.head(3) if role == "Citizen" else raw_df.head())

    # Detect year columns
    year_pattern = re.compile(r'(\d{4})[-–](\d{4})')
    date_value_cols = [col for col in raw_df.columns if year_pattern.search(col)]
    if not date_value_cols:
        st.warning("❗ No year info found in column names. Expect columns like 'Actuals 2021-2022'.")
        st.stop()
    st.info("🔁 Reshaping data for forecasting...")

    melted_df = raw_df.melt(
        id_vars=[col for col in raw_df.columns if col not in date_value_cols],
        value_vars=date_value_cols,
        var_name='YearLabel',
        value_name='Amount'
    )
    melted_df['Year'] = melted_df['YearLabel'].apply(lambda x: int(year_pattern.search(x).group(1)) if year_pattern.search(x) else None)
    melted_df['Amount'] = pd.to_numeric(melted_df['Amount'], errors='coerce')
    df_cleaned = melted_df.dropna(subset=['Year', 'Amount'])

    st.subheader("📄 Reshaped Data Preview")
    st.dataframe(df_cleaned.head(3) if role == "Citizen" else df_cleaned)

    object_columns = df_cleaned.select_dtypes(include=["object"]).columns.tolist()
    date_col = 'Year'
    value_col = 'Amount'
    category_col = st.selectbox("🏢 Select Ministry/Department Column", object_columns)
    selected_category = st.selectbox(f"🎯 Select a specific {category_col}", df_cleaned[category_col].dropna().unique())
    model_choice = st.selectbox("🧐 Choose Forecasting Model", ["Prophet", "ARIMA", "XGBoost"])

    if st.button("Train and Forecast"):
        try:
            filtered_df = df_cleaned[df_cleaned[category_col] == selected_category]
            selected_df = filtered_df.groupby(date_col)[value_col].sum().reset_index()
            selected_df[date_col] = pd.to_datetime(selected_df[date_col], format='%Y')
            if len(selected_df) < 2:
                st.error("❌ Not enough data after filtering. Try another category.")
                st.stop()
            forecast_display = None

            # Prophet
            if model_choice == "Prophet":
                from prophet import Prophet
                prophet_df = selected_df.rename(columns={date_col: "ds", value_col: "y"})
                model = Prophet()
                model.fit(prophet_df)
                future = model.make_future_dataframe(periods=5, freq='Y')
                forecast = model.predict(future)
                st.subheader("📈 Forecast Plot")
                st.line_chart(forecast[["ds", "yhat"]].set_index("ds"))
                forecast_display = forecast[["ds", "yhat"]].tail(5).copy()
                forecast_display.columns = ["Year", "Forecasted Amount"]

            # ARIMA
            elif model_choice == "ARIMA":
                from statsmodels.tsa.arima.model import ARIMA
                ts = selected_df.set_index(date_col)[value_col]
                model = ARIMA(ts, order=(1, 1, 1))
                model_fit = model.fit()
                forecast = model_fit.forecast(steps=5)
                forecast_display = pd.DataFrame({
                    "Year": pd.date_range(start=ts.index[-1] + pd.DateOffset(years=1), periods=5, freq='Y'),
                    "Forecasted Amount": forecast
                })
                st.line_chart(pd.concat([ts, forecast], axis=0))

            # XGBoost
            elif model_choice == "XGBoost":
                from xgboost import XGBRegressor
                selected_df['YearInt'] = selected_df[date_col].dt.year
                X = selected_df[['YearInt']]
                y = selected_df[value_col]
                model = XGBRegressor(n_estimators=100)
                model.fit(X, y)
                future_years = pd.DataFrame({'YearInt': range(X['YearInt'].max() + 1, X['YearInt'].max() + 6)})
                y_pred = model.predict(future_years)
                forecast_display = pd.DataFrame({
                    "Year": pd.to_datetime(future_years['YearInt'], format='%Y'),
                    "Forecasted Amount": y_pred
                })
                full_years = pd.concat([X, pd.DataFrame({'YearInt': future_years['YearInt']})])
                full_values = pd.concat([y, pd.Series(y_pred)])
                st.line_chart(pd.DataFrame({
                    "Year": pd.to_datetime(full_years['YearInt'], format='%Y'),
                    "Amount": full_values
                }).set_index("Year"))

            # Display forecast
            if forecast_display is not None:
                st.subheader("📊 Forecast Data (Next 5 Years)")
                st.dataframe(forecast_display.head(2) if role == "Citizen" else forecast_display)
                latest_actual = selected_df[value_col].iloc[-1]
                latest_forecast = forecast_display["Forecasted Amount"].iloc[0]
                diff = latest_actual - latest_forecast
                status = "Overspending" if diff > 0 else "Underspending"
                status_color = "🔴" if diff > 0 else "🔵"
                st.markdown(f"**Latest Actual:** ₹{latest_actual:,.2f}  \n**Forecasted:** ₹{latest_forecast:,.2f}  \n**Difference:** ₹{diff:,.2f} ({status_color} **{status}**)")

                recent_trend = selected_df[value_col].pct_change().mean()
                suggested_next = (latest_actual if not np.isfinite(recent_trend) else latest_actual * (1 + recent_trend))
                st.write(f"📌 Suggested allocation for next year: **₹{suggested_next:,.2f}**")

                # Anomaly Detection
                df_for_anomaly = pd.concat([
                    selected_df[[date_col, value_col]].rename(columns={date_col: "Year", value_col: "Amount"}),
                    forecast_display.rename(columns={"Year": "Year", "Forecasted Amount": "Amount"})
                ], ignore_index=True)
                df_for_anomaly['YearInt'] = pd.to_datetime(df_for_anomaly['Year']).dt.year
                iso_model = IsolationForest(contamination=0.1, random_state=42)
                df_for_anomaly['Anomaly'] = iso_model.fit_predict(df_for_anomaly[['YearInt', 'Amount']])
                anomalies = df_for_anomaly[df_for_anomaly['Anomaly'] == -1]
                if anomalies.empty:
                    st.success("✅ No suspicious spending patterns detected.")
                else:
                    st.warning(f"📢 Alerts for Auditors\n⚠ {len(anomalies)} anomalies detected in {selected_category}")
                    if role != "Citizen":
                        st.dataframe(anomalies)
                        create_alert(selected_category, len(anomalies))  # structured for future extension

        except Exception as e:
            st.error(f"❌ Error during forecasting: {e}")

    if st.button("🔙 Back to File Upload"):
        st.session_state.step = 1
        st.rerun()
