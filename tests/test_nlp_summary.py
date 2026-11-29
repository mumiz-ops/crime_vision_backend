"""Unit tests: NLP summary generator (app/services/ml/nlp_summary.py)"""
import asyncio
import pandas as pd
from app.services.ml.nlp_summary import _risk_level, _tags, generate_nlp_summary


def test_risk_level_high_on_big_increase():
    assert _risk_level(20, 0) == "High"


def test_risk_level_high_on_many_anomalies():
    assert _risk_level(0, 5) == "High"


def test_risk_level_medium():
    assert _risk_level(8, 0) == "Medium"
    assert _risk_level(0, 2) == "Medium"


def test_risk_level_low():
    assert _risk_level(1, 0) == "Low"


def test_tags_contain_city_crime_and_signed_change():
    tags = _tags("Lahore", "Theft", 12.34, "Medium")
    assert tags[0] == "Elevated Risk"
    assert "Lahore" in tags and "Theft +12.3%" in tags


def test_tags_negative_change_has_no_plus():
    assert "Theft -5.0%" in _tags("Lahore", "Theft", -5.0, "Low")


def _df(prev=10, curr=20, days=60):
    dates = pd.date_range("2026-01-01", periods=days)
    counts = [prev if i < days // 2 else curr for i in range(days)]
    return pd.DataFrame({"date": dates, "crime_type": "Theft", "count": counts})


def test_summary_structure_and_city():
    out = asyncio.run(generate_nlp_summary(_df(), "Karachi"))
    assert {"city", "summary", "tags", "risk_level", "generated_at"} <= set(out)
    assert out["city"] == "Karachi" and "Karachi" in out["summary"]


def test_summary_reports_rise_when_crime_increases():
    out = asyncio.run(generate_nlp_summary(_df(prev=10, curr=30), "Karachi"))
    assert "rise" in out["summary"] and out["risk_level"] == "High"


def test_summary_reports_decline_when_crime_drops():
    out = asyncio.run(generate_nlp_summary(_df(prev=30, curr=10), "Karachi"))
    assert "decline" in out["summary"]
