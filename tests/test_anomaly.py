"""Unit tests: anomaly detection (app/services/ml/anomaly.py).
The TensorFlow autoencoder is replaced by a stub so tests stay fast."""
import asyncio
import numpy as np
import pandas as pd
import pytest
from app.services.ml import anomaly


def make_df(days=40, spike_day=None, spike=200):
    dates = pd.date_range("2026-01-01", periods=days)
    counts = [10 + (i % 3) for i in range(days)]
    if spike_day is not None:
        counts[spike_day] = spike
    return pd.DataFrame({"date": dates, "crime_type": "Theft", "count": counts})


def test_build_features_shape_and_no_nans():
    daily = pd.DataFrame({"ds": pd.date_range("2026-01-01", periods=20), "y": range(20)})
    X = anomaly.build_features(daily)
    assert X.shape == (20, 8)
    assert not np.isnan(X).any()


def test_isolation_forest_flags_obvious_spike():
    daily = pd.DataFrame({"ds": pd.date_range("2026-01-01", periods=40),
                          "y": [10 + (i % 3) for i in range(40)]})
    daily.loc[25, "y"] = 300
    flags, scores = anomaly.run_isolation_forest(anomaly.build_features(daily))
    assert flags[25]
    assert scores.min() >= 0 and scores.max() <= 1


def test_detect_requires_at_least_14_days():
    with pytest.raises(ValueError, match="14 days"):
        asyncio.run(anomaly.detect_anomalies(make_df(days=10), "Lahore"))


def test_detect_returns_expected_structure(monkeypatch):
    monkeypatch.setattr(anomaly, "run_autoencoder",
                        lambda X: (np.zeros(len(X), dtype=bool), np.zeros(len(X))))
    out = asyncio.run(anomaly.detect_anomalies(make_df(spike_day=30), "Lahore", lookback_days=60))
    assert out["city"] == "Lahore"
    assert out["anomalies_found"] == sum(r["is_anomaly"] for r in out["results"])
    assert out["anomalies_found"] >= 1
    first = out["results"][0]
    assert {"date", "value", "is_anomaly", "anomaly_score", "confidence"} <= set(first)


def test_detect_flags_the_spike_date(monkeypatch):
    monkeypatch.setattr(anomaly, "run_autoencoder",
                        lambda X: (np.zeros(len(X), dtype=bool), np.zeros(len(X))))
    out = asyncio.run(anomaly.detect_anomalies(make_df(spike_day=30), "Lahore", lookback_days=60))
    flagged = [r["date"] for r in out["results"] if r["is_anomaly"]]
    assert "2026-01-31" in flagged
