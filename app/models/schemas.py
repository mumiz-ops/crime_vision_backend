from pydantic import BaseModel, EmailStr, Field
from typing import Optional, List, Dict, Any
from datetime import datetime
from enum import Enum

# ── Enums ──
class UserRole(str, Enum):
    admin   = "Admin"
    analyst = "Analyst"
    viewer  = "Viewer"

class City(str, Enum):
    lahore    = "Lahore"
    karachi   = "Karachi"
    islamabad = "Islamabad"

# ── Auth Models ──
class UserCreate(BaseModel):
    name:     str
    email:    EmailStr
    password: str
    role:     UserRole = UserRole.viewer

class UserLogin(BaseModel):
    email:    EmailStr
    password: str

class UserOut(BaseModel):
    id:    str
    name:  str
    email: str
    role:  UserRole

class Token(BaseModel):
    access_token: str
    token_type:   str = "bearer"
    user:         UserOut

# ── Crime Record ──
class CrimeRecord(BaseModel):
    city:        City
    date:        datetime
    crime_type:  str
    location:    Optional[str] = None
    description: Optional[str] = None
    latitude:    Optional[float] = None
    longitude:   Optional[float] = None
    count:       int = 1

# ── Upload ──
class UploadConfig(BaseModel):
    city:           City
    date_column:    str = "date"
    category_column: str = "crime_type"
    preprocessing:  str = "remove_nulls"

# ── Prediction ──
class ForecastRequest(BaseModel):
    city:       City
    crime_type: Optional[str] = None
    days:       int = Field(default=7, ge=1, le=30)
    model:      str = Field(default="lstm", pattern="^(lstm|prophet)$")

class ForecastPoint(BaseModel):
    date:       str
    predicted:  float
    lower:      float
    upper:      float

class ForecastResponse(BaseModel):
    city:       str
    crime_type: Optional[str]
    model:      str
    accuracy:   float
    forecast:   List[ForecastPoint]
    shap_values: Optional[Dict[str, float]] = None

# ── Anomaly ──
class AnomalyRequest(BaseModel):
    city:       City
    crime_type: Optional[str] = None
    model:      str = Field(default="isolation_forest", pattern="^(isolation_forest|autoencoder)$")

class AnomalyRecord(BaseModel):
    date:        str
    value:       float
    is_anomaly:  bool
    score:       float
    confidence:  float

class AnomalyResponse(BaseModel):
    city:      str
    model:     str
    precision: float
    anomalies: List[AnomalyRecord]
    total_anomalies: int

# ── Dashboard Stats ──
class DashboardStats(BaseModel):
    total_crimes:    int
    active_anomalies: int
    forecast_accuracy: float
    alerts_triggered: int
    city:            str
    period_days:     int = 30
    crimes_by_category: Dict[str, int]
    trend_pct:       float

# ── Alert ──
class Alert(BaseModel):
    id:          Optional[str] = None
    city:        str
    message:     str
    severity:    str  # high / medium / low
    trigger_type: str  # autoencoder / threshold
    created_at:  datetime = Field(default_factory=datetime.utcnow)
    resolved:    bool = False
