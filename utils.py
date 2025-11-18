# utils.py

def get_model(model_choice):
    if model_choice == "Prophet":
        from prophet import Prophet
        return Prophet
    elif model_choice == "ARIMA":
        from statsmodels.tsa.arima.model import ARIMA
        return ARIMA
    elif model_choice == "XGBoost":
        import xgboost as xgb
        return xgb.XGBRegressor
    else:
        raise ValueError("Unknown model selected.")


def evaluate_models(train_df, test_df, target_column):
    """
    Train Prophet, ARIMA, and XGBoost on the same dataset
    and return accuracy metrics for comparison.
    """
    import pandas as pd
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    import numpy as np

    results = {}

    # Prophet
    try:
        from prophet import Prophet
        prophet_df = train_df.rename(columns={"date": "ds", target_column: "y"})
        prophet_model = Prophet()
        prophet_model.fit(prophet_df)

        future = test_df.rename(columns={"date": "ds"})
        forecast = prophet_model.predict(future)
        y_true = test_df[target_column].values
        y_pred = forecast["yhat"].values
        results["Prophet"] = {
            "MAE": mean_absolute_error(y_true, y_pred),
            "RMSE": np.sqrt(mean_squared_error(y_true, y_pred))
        }
    except Exception as e:
        results["Prophet"] = f"Error: {e}"

    # ARIMA
    try:
        from statsmodels.tsa.arima.model import ARIMA
        arima_model = ARIMA(train_df[target_column], order=(5, 1, 0))
        arima_fit = arima_model.fit()
        forecast = arima_fit.forecast(steps=len(test_df))
        y_true = test_df[target_column].values
        results["ARIMA"] = {
            "MAE": mean_absolute_error(y_true, forecast),
            "RMSE": np.sqrt(mean_squared_error(y_true, forecast))
        }
    except Exception as e:
        results["ARIMA"] = f"Error: {e}"

    # XGBoost
    try:
        import xgboost as xgb
        xgb_model = xgb.XGBRegressor(objective='reg:squarederror')
        # Use lag features for XGBoost
        train_df["lag1"] = train_df[target_column].shift(1)
        train_df = train_df.dropna()
        X_train = train_df[["lag1"]]
        y_train = train_df[target_column]
        
        test_df["lag1"] = test_df[target_column].shift(1)
        test_df = test_df.dropna()
        X_test = test_df[["lag1"]]
        y_test = test_df[target_column]

        xgb_model.fit(X_train, y_train)
        y_pred = xgb_model.predict(X_test)
        results["XGBoost"] = {
            "MAE": mean_absolute_error(y_test, y_pred),
            "RMSE": np.sqrt(mean_squared_error(y_test, y_pred))
        }
    except Exception as e:
        results["XGBoost"] = f"Error: {e}"

    return results


# ------------------------------
# Email Alert for Anomaly Detection
# ------------------------------

import smtplib
from email.mime.text import MIMEText

# --------- Configure your email settings here ---------
EMAIL_HOST = "smtp.gmail.com"
EMAIL_PORT = 587
EMAIL_HOST_USER = "your_email@gmail.com"            # <-- Replace with your Gmail address
EMAIL_HOST_PASSWORD = "your_app_password"           # <-- Replace with your Gmail App Password
EMAIL_FROM = EMAIL_HOST_USER
EMAIL_TO = "recipient_email@example.com"             # <-- Replace with recipient email(s)


def send_alert_email(subject, body):
    msg = MIMEText(body)
    msg['Subject'] = subject
    msg['From'] = EMAIL_FROM
    msg['To'] = EMAIL_TO

    try:
        server = smtplib.SMTP(EMAIL_HOST, EMAIL_PORT)
        server.starttls()
        server.login(EMAIL_HOST_USER, EMAIL_HOST_PASSWORD)
        server.sendmail(EMAIL_FROM, [EMAIL_TO], msg.as_string())
        server.quit()
        return True
    except Exception as e:
        print(f"Failed to send alert email: {e}")
        return False   