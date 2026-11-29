"""Unit tests: request/response schemas (app/schemas/*.py)"""
import pytest
from pydantic import ValidationError
from app.schemas.auth import UserRegister, RoleEnum
from app.schemas.ml import ForecastRequest, AnomalyRequest, AnomalyPoint


def test_register_defaults_to_viewer_role():
    u = UserRegister(name="A", email="a@b.com", password="x")
    assert u.role == RoleEnum.viewer


def test_register_rejects_invalid_email():
    with pytest.raises(ValidationError):
        UserRegister(name="A", email="not-an-email", password="x")


def test_register_rejects_unknown_role():
    with pytest.raises(ValidationError):
        UserRegister(name="A", email="a@b.com", password="x", role="Superuser")


def test_forecast_request_defaults():
    r = ForecastRequest(city="Lahore")
    assert r.days == 7 and r.crime_type is None


def test_anomaly_request_default_lookback():
    assert AnomalyRequest(city="Lahore").lookback_days == 30


def test_anomaly_point_requires_all_fields():
    with pytest.raises(ValidationError):
        AnomalyPoint(date="2026-01-01", value=1.0)
