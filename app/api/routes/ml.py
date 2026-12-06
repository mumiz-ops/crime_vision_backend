from fastapi import APIRouter, HTTPException, Depends, Query
from typing import Optional
import pandas as pd
from datetime import datetime

from app.core.security import require_roles, get_current_user
from app.schemas.ml import ForecastRequest, ForecastResponse, AnomalyRequest, AnomalyResponse, NLPResponse
from app.services.ml.forecasting import forecast_crimes
from app.services.ml.anomaly import detect_anomalies
from app.services.ml.nlp_summary import generate_nlp_summary
from app.db.database import db

router = APIRouter(prefix="/api/ml", tags=["ML"])


async def _load_city_data(city: str, lookback_days: int = 365) -> pd.DataFrame:
    """Load crime records for a city from MongoDB."""
    cursor = db.crime_records.find(
        {"city": city},
        {"_id": 0, "date": 1, "crime_type": 1, "count": 1, "area": 1}
    ).limit(100_000)

    records = [doc async for doc in cursor]
    if not records:
        raise HTTPException(404, f"No data found for city: {city}. Upload a dataset first.")

    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(df["date"])
    cutoff = df["date"].max() - pd.Timedelta(days=lookback_days)
    return df[df["date"] >= cutoff]


# ── Forecast ──
@router.post("/forecast", response_model=ForecastResponse)
async def forecast(
    body: ForecastRequest,
    current_user=Depends(get_current_user),
):
    df = await _load_city_data(body.city)
    try:
        result = await forecast_crimes(df, body.city, body.days, body.crime_type)
    except ValueError as e:
        raise HTTPException(422, str(e))
    except Exception as e:
        raise HTTPException(500, f"Forecasting failed: {e}")

    # Persist result
    await db.predictions.insert_one({**result, "created_at": datetime.utcnow()})
    return result


# ── Anomaly Detection ──
@router.post("/anomaly", response_model=AnomalyResponse)
async def anomaly(
    body: AnomalyRequest,
    current_user=Depends(get_current_user),
):
    df = await _load_city_data(body.city, lookback_days=body.lookback_days + 14)
    try:
        result = await detect_anomalies(df, body.city, body.lookback_days)
    except ValueError as e:
        raise HTTPException(422, str(e))
    except Exception as e:
        raise HTTPException(500, f"Anomaly detection failed: {e}")

    # Persist anomalies
    flagged = [r for r in result["results"] if r["is_anomaly"]]
    if flagged:
        # Upsert per (city, date): re-running detection must not create duplicates
        for f in flagged:
            await db.anomalies.update_one(
                {"city": body.city, "date": f["date"]},
                {"$set": {**f, "city": body.city, "detected_at": datetime.utcnow()},
                 "$setOnInsert": {"resolved": False}},
                upsert=True,
            )

    return result


# ── NLP Summary ──
@router.get("/summary", response_model=NLPResponse)
async def nlp_summary(
    city: str = Query(...),
    current_user=Depends(get_current_user),
):
    df = await _load_city_data(city, lookback_days=60)
    try:
        n_anom = await db.anomalies.count_documents({"city": city, "is_anomaly": True, "resolved": {"$ne": True}})
        result = await generate_nlp_summary(df, city, n_anom)
    except Exception as e:
        raise HTTPException(500, f"Summary generation failed: {e}")
    return result


# ── Dashboard stats ──
@router.get("/dashboard")
async def dashboard_stats(
    city: str = Query(...),
    current_user=Depends(get_current_user),
):
    df = await _load_city_data(city, lookback_days=60)
    if df.empty:
        raise HTTPException(404, "No data")

    # Same 30-day windows as the AI summary (nlp_summary.py)
    latest = df["date"].max()
    curr_start = latest - pd.Timedelta(days=30)
    prev_start = curr_start - pd.Timedelta(days=30)
    curr = df[df["date"] > curr_start]
    prev = df[(df["date"] > prev_start) & (df["date"] <= curr_start)]

    total = int(curr["count"].sum())
    by_type = curr.groupby("crime_type")["count"].sum().to_dict()
    prev_total = int(prev["count"].sum()) or 1
    pct_change = round((total - prev_total) / prev_total * 100, 1)

    # Active anomalies
    anomaly_count = await db.anomalies.count_documents({"city": city, "is_anomaly": True})

    # Accuracy of the latest stored forecast for this region (None if never run)
    last_fc = await db.predictions.find_one(
        {"city": city, "accuracy": {"$exists": True}},
        {"_id": 0, "accuracy": 1},
        sort=[("created_at", -1)],
    )
    forecast_accuracy = last_fc["accuracy"] if last_fc else None

    # Accuracy of the latest stored forecast for this region (None if never run)
    last_fc = await db.predictions.find_one(
        {"city": city, "accuracy": {"$exists": True}},
        {"_id": 0, "accuracy": 1},
        sort=[("created_at", -1)],
    )
    forecast_accuracy = last_fc["accuracy"] if last_fc else None

    return {
        "city":             city,
        "total_crimes_30d": total,
        "pct_change":       pct_change,
        "by_category":      by_type,
        "active_anomalies": anomaly_count,
        "forecast_accuracy": forecast_accuracy,
    }


# ── Monthly timeline ──
@router.get("/timeline")
async def timeline(
    city: str = Query(...),
    months: int = Query(24, ge=3, le=120),
    current_user=Depends(get_current_user),
):
    df = await _load_city_data(city, lookback_days=months * 31)
    df["month"] = df["date"].dt.strftime("%Y-%m")
    monthly = df.groupby("month")["count"].sum().sort_index().tail(months)
    return {
        "city":   city,
        "points": [{"month": m, "count": int(c)} for m, c in monthly.items()],
    }
