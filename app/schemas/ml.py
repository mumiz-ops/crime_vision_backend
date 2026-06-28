from pydantic import BaseModel
from typing import List, Optional, Dict, Any
from datetime import datetime


# ── Forecast ──
class ForecastRequest(BaseModel):
    city: str
    days: int = 7
    crime_type: Optional[str] = None   # None = all types


class ForecastPoint(BaseModel):
    date: str
    predicted: float
    lower: float
    upper: float


class ForecastResponse(BaseModel):
    city: str
    crime_type: str
    model_used: str
    accuracy: float
    forecast: List[ForecastPoint]
    shap_values: Dict[str, float]


# ── Anomaly ──
class AnomalyRequest(BaseModel):
    city: str
    lookback_days: int = 30


class AnomalyPoint(BaseModel):
    date: str
    value: float
    is_anomaly: bool
    anomaly_score: float
    confidence: float


class AnomalyResponse(BaseModel):
    city: str
    model_used: str
    precision: float
    anomalies_found: int
    results: List[AnomalyPoint]


# ── Upload ──
class UploadResponse(BaseModel):
    dataset_id: str
    filename: str
    rows: int
    columns: List[str]
    city: str
    uploaded_at: datetime
    status: str


# ── NLP Summary ──
class NLPResponse(BaseModel):
    city: str
    summary: str
    tags: List[str]
    risk_level: str
    generated_at: datetime


# ── Alert ──
class AlertOut(BaseModel):
    id: str
    city: str
    message: str
    severity: str        # high / medium / low
    trigger_type: str    # autoencoder / threshold
    created_at: datetime
    resolved: bool
