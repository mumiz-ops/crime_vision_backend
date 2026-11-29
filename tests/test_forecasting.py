"""Unit tests: forecasting service (app/services/ml/forecasting.py).
Prophet is replaced by a stub so tests stay fast."""
import asyncio
import numpy as np
import pandas as pd
import pytest
from app.services.ml import forecasting


def make_df(days=30):
    return pd.DataFrame({"date": pd.date_range("2026-01-01", periods=days),
                         "crime_type": ["Theft"] * days, "count": [10 + i % 5 for i in range(days)]})


def fake_prophet(daily, days):
    ds = pd.date_range(daily["ds"].max() + pd.Timedelta(days=1), periods=days)
    fc = pd.DataFrame({"ds": ds, "yhat": [12.0] * days, "yhat_lower": [8.0] * days, "yhat_upper": [16.0] * days})
    return fc, 0.9


def test_needs_at_least_10_days():
    with pytest.raises(ValueError, match="10 days"):
        asyncio.run(forecasting.forecast_crimes(make_df(5), "Lahore"))


def test_forecast_structure_and_length(monkeypatch):
    monkeypatch.setattr(forecasting, "run_prophet", fake_prophet)
    out = asyncio.run(forecasting.forecast_crimes(make_df(), "Lahore", days=7))
    assert out["model_used"] == "Prophet"
    assert len(out["forecast"]) == 7
    assert out["crime_type"] == "all"
    assert 0 <= out["accuracy"] <= 1


def test_forecast_bounds_are_ordered(monkeypatch):
    monkeypatch.setattr(forecasting, "run_prophet", fake_prophet)
    out = asyncio.run(forecasting.forecast_crimes(make_df(), "Lahore", days=5))
    for p in out["forecast"]:
        assert p["lower"] <= p["predicted"] <= p["upper"]


def test_crime_type_filter_is_case_insensitive(monkeypatch):
    monkeypatch.setattr(forecasting, "run_prophet", fake_prophet)
    out = asyncio.run(forecasting.forecast_crimes(make_df(), "Lahore", days=3, crime_type="theft"))
    assert out["crime_type"] == "theft"


def test_unknown_crime_type_has_no_data(monkeypatch):
    monkeypatch.setattr(forecasting, "run_prophet", fake_prophet)
    with pytest.raises(ValueError):
        asyncio.run(forecasting.forecast_crimes(make_df(), "Lahore", crime_type="Murder"))


def test_shap_values_cover_all_features_and_sum_to_one():
    daily = pd.DataFrame({"ds": pd.date_range("2026-01-01", periods=60),
                          "y": [10 + (i % 7) * 2 for i in range(60)]})
    vals = forecasting.compute_shap_for_forecast(daily)
    assert set(vals) == {"day_of_week", "month", "day_of_month", "week_of_year", "is_weekend"}
    assert abs(sum(vals.values()) - 1.0) < 0.01
