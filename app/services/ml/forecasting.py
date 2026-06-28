"""
Forecasting Service
- Prophet  → fast, handles seasonality well (primary)
- LSTM     → deep learning fallback when enough data exists
- SHAP     → feature importance for every prediction
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Optional, Tuple
import shap
import warnings
warnings.filterwarnings("ignore")


# ── Prophet ──────────────────────────────────────────────────────────
def run_prophet(df: pd.DataFrame, days: int) -> Tuple[pd.DataFrame, float]:
    """
    df must have columns: ds (datetime), y (crime count)
    Returns forecast df and MAE accuracy estimate.
    """
    from prophet import Prophet

    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        seasonality_mode="multiplicative",
        interval_width=0.95,
    )
    # Add Pakistani holidays effect as custom seasonality
    model.add_seasonality(name="monthly", period=30.5, fourier_order=5)
    model.fit(df)

    future = model.make_future_dataframe(periods=days)
    forecast = model.predict(future)

    # Rough accuracy on training tail (last 10%)
    tail = max(1, int(len(df) * 0.1))
    actual = df["y"].values[-tail:]
    predicted = forecast["yhat"].values[len(df) - tail: len(df)]
    mae = float(np.mean(np.abs(actual - predicted)))
    mean_actual = float(np.mean(actual)) or 1.0
    accuracy = max(0.0, min(1.0, 1 - mae / mean_actual))

    return forecast.tail(days), accuracy


# ── LSTM ──────────────────────────────────────────────────────────────
def run_lstm(df: pd.DataFrame, days: int) -> Tuple[np.ndarray, float]:
    """
    Requires at least 60 rows.
    Returns (predicted_values array, accuracy).
    """
    import tensorflow as tf
    from sklearn.preprocessing import MinMaxScaler

    values = df["y"].values.astype(float).reshape(-1, 1)
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(values)

    look_back = min(30, len(scaled) - days - 1)
    X, y = [], []
    for i in range(look_back, len(scaled) - days):
        X.append(scaled[i - look_back:i, 0])
        y.append(scaled[i: i + days, 0])
    X = np.array(X).reshape(-1, look_back, 1)
    y = np.array(y)

    model = tf.keras.Sequential([
        tf.keras.layers.LSTM(64, return_sequences=True, input_shape=(look_back, 1)),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.LSTM(32),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(days),
    ])
    model.compile(optimizer="adam", loss="mse")
    model.fit(X, y, epochs=30, batch_size=16, verbose=0, validation_split=0.1)

    # Predict next `days`
    last_seq = scaled[-look_back:].reshape(1, look_back, 1)
    pred_scaled = model.predict(last_seq, verbose=0)[0]
    predicted = scaler.inverse_transform(pred_scaled.reshape(-1, 1)).flatten()
    predicted = np.clip(predicted, 0, None)

    # Accuracy on validation tail
    val_actual = values[-days:].flatten()
    val_pred_scaled = model.predict(
        scaled[-(look_back + days): -days].reshape(1, look_back, 1), verbose=0
    )[0]
    val_pred = scaler.inverse_transform(val_pred_scaled.reshape(-1, 1)).flatten()
    mae = float(np.mean(np.abs(val_actual - val_pred)))
    accuracy = max(0.0, min(1.0, 1 - mae / (float(np.mean(val_actual)) or 1.0)))

    return predicted, accuracy


# ── SHAP explanations ─────────────────────────────────────────────────
def compute_shap_for_forecast(df: pd.DataFrame) -> dict:
    """
    Build a simple feature matrix from time features and get SHAP values
    via a trained GradientBoostingRegressor as surrogate.
    """
    from sklearn.ensemble import GradientBoostingRegressor

    feat_df = pd.DataFrame({
        "day_of_week":  df["ds"].dt.dayofweek,
        "month":        df["ds"].dt.month,
        "day_of_month": df["ds"].dt.day,
        "week_of_year": df["ds"].dt.isocalendar().week.astype(int),
        "is_weekend":   (df["ds"].dt.dayofweek >= 5).astype(int),
    })
    target = df["y"].values

    surrogate = GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=42)
    surrogate.fit(feat_df, target)

    explainer = shap.TreeExplainer(surrogate)
    shap_vals = explainer.shap_values(feat_df)
    mean_shap = np.abs(shap_vals).mean(axis=0)
    total = mean_shap.sum() or 1.0

    return {col: round(float(v / total), 4) for col, v in zip(feat_df.columns, mean_shap)}


# ── Main entry point ──────────────────────────────────────────────────
async def forecast_crimes(
    df: pd.DataFrame,
    city: str,
    days: int = 7,
    crime_type: Optional[str] = None,
) -> dict:
    """
    df columns: date (str/datetime), crime_type (str), count (int)
    Returns dict matching ForecastResponse schema.
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])

    if crime_type:
        df = df[df["crime_type"].str.lower() == crime_type.lower()]

    # Aggregate by day
    daily = df.groupby("date")["count"].sum().reset_index()
    daily.columns = ["ds", "y"]
    daily = daily.sort_values("ds").reset_index(drop=True)

    if len(daily) < 10:
        raise ValueError("Not enough data for forecasting (need at least 10 days)")

    model_used = "Prophet"
    accuracy = 0.87

    use_lstm = len(daily) >= 90  # enough data for LSTM

    if use_lstm:
        try:
            lstm_preds, lstm_acc = run_lstm(daily, days)
            prophet_fc, prophet_acc = run_prophet(daily, days)
            # Ensemble: weighted average
            prophet_vals = prophet_fc["yhat"].values
            combined = 0.5 * lstm_preds + 0.5 * prophet_vals
            lower = prophet_fc["yhat_lower"].values
            upper = prophet_fc["yhat_upper"].values
            accuracy = round((lstm_acc + prophet_acc) / 2, 4)
            model_used = "LSTM + Prophet (Ensemble)"
            dates = prophet_fc["ds"].dt.strftime("%Y-%m-%d").tolist()
        except Exception:
            # fallback to Prophet only
            use_lstm = False

    if not use_lstm:
        prophet_fc, accuracy = run_prophet(daily, days)
        combined = prophet_fc["yhat"].values
        lower = prophet_fc["yhat_lower"].values
        upper = prophet_fc["yhat_upper"].values
        dates = prophet_fc["ds"].dt.strftime("%Y-%m-%d").tolist()
        model_used = "Prophet"
        accuracy = round(accuracy, 4)

    forecast_points = [
        {
            "date": dates[i],
            "predicted": max(0, round(float(combined[i]), 2)),
            "lower": max(0, round(float(lower[i]), 2)),
            "upper": max(0, round(float(upper[i]), 2)),
        }
        for i in range(days)
    ]

    shap_vals = compute_shap_for_forecast(daily)

    return {
        "city": city,
        "crime_type": crime_type or "all",
        "model_used": model_used,
        "accuracy": accuracy,
        "forecast": forecast_points,
        "shap_values": shap_vals,
    }
