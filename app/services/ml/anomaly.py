"""
Anomaly Detection Service
- Isolation Forest  → fast, unsupervised (primary)
- Autoencoder       → deep learning, catches complex patterns (secondary)
- Final flag = OR of both models (high recall)
"""
import numpy as np
import pandas as pd
from typing import Tuple
import warnings
warnings.filterwarnings("ignore")


# ── Feature engineering ───────────────────────────────────────────────
def build_features(daily: pd.DataFrame) -> np.ndarray:
    """
    daily: ds (datetime), y (count)
    Returns feature matrix.
    """
    df = daily.copy().sort_values("ds").reset_index(drop=True)
    df["rolling_7"]  = df["y"].rolling(7, min_periods=1).mean()
    df["rolling_14"] = df["y"].rolling(14, min_periods=1).mean()
    df["rolling_std"]= df["y"].rolling(7, min_periods=1).std().fillna(0)
    df["day_of_week"]= df["ds"].dt.dayofweek
    df["month"]      = df["ds"].dt.month
    df["lag1"]       = df["y"].shift(1).fillna(0)
    df["lag7"]       = df["y"].shift(7).fillna(0)
    feat_cols = ["y","rolling_7","rolling_14","rolling_std",
                 "day_of_week","month","lag1","lag7"]
    return df[feat_cols].values.astype(float)


# ── Isolation Forest ──────────────────────────────────────────────────
def run_isolation_forest(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Returns (is_anomaly bool array, anomaly_score float array 0-1)."""
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import MinMaxScaler

    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    model = IsolationForest(
        n_estimators=200,
        contamination=0.05,
        random_state=42,
        n_jobs=-1,
    )
    preds  = model.fit_predict(X_scaled)          # -1 = anomaly, 1 = normal
    scores = model.score_samples(X_scaled)        # more negative = more anomalous

    # Normalise scores to 0-1 (1 = most anomalous)
    scores_norm = 1 - (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)
    is_anomaly  = preds == -1

    return is_anomaly, scores_norm


# ── Autoencoder ───────────────────────────────────────────────────────
def run_autoencoder(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Returns (is_anomaly bool array, reconstruction_error array 0-1)."""
    import tensorflow as tf
    from sklearn.preprocessing import MinMaxScaler

    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X).astype("float32")

    n_features = X_scaled.shape[1]
    inp = tf.keras.Input(shape=(n_features,))
    encoded = tf.keras.layers.Dense(16, activation="relu")(inp)
    encoded = tf.keras.layers.Dense(8,  activation="relu")(encoded)
    decoded = tf.keras.layers.Dense(16, activation="relu")(encoded)
    decoded = tf.keras.layers.Dense(n_features, activation="sigmoid")(decoded)

    ae = tf.keras.Model(inp, decoded)
    ae.compile(optimizer="adam", loss="mse")
    ae.fit(X_scaled, X_scaled, epochs=50, batch_size=16, verbose=0,
           validation_split=0.1, callbacks=[
               tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)
           ])

    reconstructed   = ae.predict(X_scaled, verbose=0)
    recon_error     = np.mean(np.abs(X_scaled - reconstructed), axis=1)

    # Threshold: mean + 2*std
    threshold       = recon_error.mean() + 2 * recon_error.std()
    is_anomaly      = recon_error > threshold

    # Normalise 0-1
    recon_norm = (recon_error - recon_error.min()) / (recon_error.max() - recon_error.min() + 1e-9)

    return is_anomaly, recon_norm


# ── Main entry point ──────────────────────────────────────────────────
async def detect_anomalies(df: pd.DataFrame, city: str, lookback_days: int = 30) -> dict:
    """
    df columns: date, crime_type, count
    Returns dict matching AnomalyResponse schema.
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])

    # Use last N days
    cutoff = df["date"].max() - pd.Timedelta(days=lookback_days)
    df = df[df["date"] >= cutoff]

    daily = df.groupby("date")["count"].sum().reset_index()
    daily.columns = ["ds", "y"]
    daily = daily.sort_values("ds").reset_index(drop=True)

    if len(daily) < 14:
        raise ValueError("Need at least 14 days of data for anomaly detection")

    X = build_features(daily)

    # Run both models
    iso_flag,  iso_score  = run_isolation_forest(X)
    ae_flag,   ae_score   = run_autoencoder(X)

    # Ensemble: average scores, flag if either flags
    combined_score = (iso_score + ae_score) / 2
    final_flag     = iso_flag | ae_flag

    anomaly_count  = int(final_flag.sum())
    # Model agreement: share of flagged days on which both models agree.
    # This is NOT validated precision (no labelled ground truth exists).
    agree = np.sum(iso_flag & ae_flag)
    precision = round(float(agree / max(anomaly_count, 1)), 4)

    results = []
    for i, row in daily.iterrows():
        results.append({
            "date":          row["ds"].strftime("%Y-%m-%d"),
            "value":         float(row["y"]),
            "is_anomaly":    bool(final_flag[i]),
            "anomaly_score": round(float(combined_score[i]), 4),
            "confidence":    round(float(combined_score[i]) * 0.9 + 0.05, 4),
        })

    return {
        "city":            city,
        "model_used":      "Isolation Forest + Autoencoder (Ensemble)",
        "precision":       precision,
        "anomalies_found": anomaly_count,
        "results":         results,
    }
