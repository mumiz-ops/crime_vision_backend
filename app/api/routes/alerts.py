from fastapi import APIRouter, Depends, Query
from typing import List
from datetime import datetime
from bson import ObjectId

from app.core.security import get_current_user, require_roles
from app.db.database import db

router = APIRouter(prefix="/api/alerts", tags=["Alerts"])


@router.get("/")
async def get_alerts(
    city: str = Query(None),
    resolved: bool = Query(False),
    limit: int = Query(20),
    current_user=Depends(get_current_user),
):
    query = {"resolved": resolved}
    if city:
        query["city"] = city

    cursor = db.anomalies.find(query).sort("detected_at", -1).limit(limit)
    alerts = []
    async for doc in cursor:
        severity = "high" if doc.get("anomaly_score", 0) > 0.7 else \
                   "medium" if doc.get("anomaly_score", 0) > 0.4 else "low"
        alerts.append({
            "id":           str(doc["_id"]),
            "city":         doc.get("city", ""),
            "date":         doc.get("date", ""),
            "value":        doc.get("value", 0),
            "anomaly_score":doc.get("anomaly_score", 0),
            "severity":     severity,
            "trigger_type": "Autoencoder + Isolation Forest",
            "detected_at":  doc.get("detected_at", datetime.utcnow()).isoformat(),
            "resolved":     doc.get("resolved", False),
        })
    return alerts


@router.patch("/{alert_id}/resolve")
async def resolve_alert(
    alert_id: str,
    current_user=Depends(require_roles("Admin", "Analyst")),
):
    await db.anomalies.update_one(
        {"_id": ObjectId(alert_id)},
        {"$set": {"resolved": True, "resolved_at": datetime.utcnow(),
                  "resolved_by": current_user["email"]}}
    )
    return {"message": "Alert resolved"}
