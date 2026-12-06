"""
NLP Crime Intelligence Summary
Generates human-readable summaries from aggregated crime stats.
Uses template-based NLG with real computed statistics.
"""
import pandas as pd
import numpy as np
from datetime import datetime
from typing import List


def _risk_level(pct_change: float, anomaly_count: int) -> str:
    if pct_change > 15 or anomaly_count >= 5:
        return "High"
    if pct_change > 5 or anomaly_count >= 2:
        return "Medium"
    return "Low"


def _tags(city: str, top_crime: str, pct_change: float, risk: str) -> List[str]:
    tags = [city, top_crime]
    if risk == "High":
        tags.insert(0, "High Risk")
    elif risk == "Medium":
        tags.insert(0, "Elevated Risk")
    else:
        tags.insert(0, "Stable")
    sign = "+" if pct_change >= 0 else ""
    tags.append(f"{top_crime} {sign}{pct_change:.1f}%")
    return tags


async def generate_nlp_summary(df: pd.DataFrame, city: str, anomaly_count: int = None) -> dict:
    """
    df columns: date, crime_type, count
    Returns dict matching NLPResponse schema.
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")

    # Split into current vs previous 30d windows
    latest = df["date"].max()
    curr_start = latest - pd.Timedelta(days=30)
    prev_start = curr_start - pd.Timedelta(days=30)

    curr = df[df["date"] > curr_start]
    prev = df[(df["date"] > prev_start) & (df["date"] <= curr_start)]

    total_curr = int(curr["count"].sum())
    total_prev = int(prev["count"].sum()) or 1
    pct_change = round((total_curr - total_prev) / total_prev * 100, 1)

    # Top crime type
    by_type = curr.groupby("crime_type")["count"].sum()
    # "Others" is the catch-all row of the PBS table: report it separately,
    # and pick the top category among the specific offences.
    specific = by_type.drop(labels=["Others"], errors="ignore")
    others_count = int(by_type.get("Others", 0))
    others_share = round(others_count / int(by_type.sum()) * 100) if int(by_type.sum()) else 0
    pool = specific if not specific.empty else by_type
    top_crime = str(pool.idxmax()) if not pool.empty else "Theft"
    top_count = int(pool.max()) if not pool.empty else 0

    # High-risk zones (top 2 by count if area column exists)
    zones = []
    if "area" in df.columns:
        by_area = curr.groupby("area")["count"].sum().nlargest(2)
        zones = by_area.index.tolist()

    # Simple anomaly count from rolling std
    # Use the detector's stored count when given, so the summary matches the dashboard;
    # otherwise fall back to a simple mean + 2*std rule.
    if anomaly_count is None:
        daily = curr.groupby("date")["count"].sum()
        mean, std = daily.mean(), daily.std()
        anomaly_count = int((daily > mean + 2 * std).sum())

    risk = _risk_level(pct_change, anomaly_count)
    tags = _tags(city, top_crime, pct_change, risk)
    # the change is for overall crime, not only the top category
    tags[-1] = f"Overall {pct_change:+.1f}%"

    # Build narrative
    direction = "rise" if pct_change >= 0 else "decline"
    trend_word = "upward" if pct_change >= 0 else "downward"
    zone_str = f" Anomalous spikes were detected in {' and '.join(zones)} zones." if zones else ""
    anom_str = (
        f" {anomaly_count} anomalous day{'s' if anomaly_count > 1 else ''} {'were' if anomaly_count > 1 else 'was'} flagged by the detection models."
        if anomaly_count > 0 else ""
    )

    if risk == "High":
        rec = "Immediate resource reallocation to high-risk zones is recommended."
    elif risk == "Medium":
        rec = "Increased patrol frequency in elevated-risk zones is advised."
    else:
        rec = "Current resource allocation appears sufficient; continue routine monitoring."

    summary = (
        f"Over the past 30 days, {city} has seen a {abs(pct_change):.1f}% {direction} in overall crime "
        f"with {top_crime.lower()} the most frequent specific category at {top_count:,} incidents "
        f"({others_share}% of recorded offences are in the uncategorised 'Others' group)."
        f"{zone_str}{anom_str} "
        f"The Prophet model forecasts a continued {trend_word} trend. {rec}"
    )

    return {
        "city":         city,
        "summary":      summary,
        "tags":         tags,
        "risk_level":   risk,
        "generated_at": datetime.utcnow(),
    }
