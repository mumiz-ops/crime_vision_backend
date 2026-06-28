"""
Dataset Upload & Preprocessing Service
- Validates CSV structure
- Cleans nulls, normalises column names
- Stores records in MongoDB
"""
import pandas as pd
import numpy as np
import io
from datetime import datetime
from typing import List, Tuple


REQUIRED_COLUMNS_VARIANTS = {
    "date":       ["date", "timestamp", "incident_date", "datetime", "reported_date"],
    "crime_type": ["crime_type", "category", "type", "crime_category", "offence_type"],
    "count":      ["count", "incidents", "total", "num_incidents", "frequency"],
}

OPTIONAL_COLUMNS = ["area", "district", "latitude", "longitude", "severity"]


def _find_column(df_cols: List[str], variants: List[str]) -> str | None:
    df_cols_lower = [c.lower().strip() for c in df_cols]
    for v in variants:
        if v in df_cols_lower:
            return df_cols[df_cols_lower.index(v)]
    return None


def preprocess_csv(content: bytes, city: str) -> Tuple[pd.DataFrame, dict]:
    """
    Reads CSV bytes, normalises columns, cleans data.
    Returns (cleaned_df, metadata_dict).
    """
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as e:
        raise ValueError(f"Cannot parse CSV: {e}")

    if df.empty:
        raise ValueError("CSV file is empty")

    original_rows = len(df)
    col_map = {}

    # Map columns
    for std_name, variants in REQUIRED_COLUMNS_VARIANTS.items():
        found = _find_column(df.columns.tolist(), variants)
        if found:
            col_map[found] = std_name
        elif std_name == "count":
            # If no count column, assume 1 incident per row
            df["count"] = 1
            col_map["count"] = "count"

    df = df.rename(columns=col_map)

    # Map optional columns
    for opt in OPTIONAL_COLUMNS:
        found = _find_column(df.columns.tolist(), [opt])
        if found and found not in df.columns:
            df = df.rename(columns={found: opt})

    # Ensure required cols present
    for col in ["date", "crime_type"]:
        if col not in df.columns:
            raise ValueError(f"Required column '{col}' not found. Detected columns: {df.columns.tolist()}")

    # Clean date
    df["date"] = pd.to_datetime(df["date"], infer_datetime_format=True, errors="coerce")
    df = df.dropna(subset=["date"])
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")

    # Clean crime_type
    df["crime_type"] = df["crime_type"].astype(str).str.strip().str.title()
    df = df[df["crime_type"].str.len() > 0]

    # Clean count
    df["count"] = pd.to_numeric(df["count"], errors="coerce").fillna(1).astype(int)
    df = df[df["count"] > 0]

    # Add city
    df["city"] = city

    # Drop full duplicates
    df = df.drop_duplicates()

    cleaned_rows = len(df)
    dropped = original_rows - cleaned_rows

    metadata = {
        "original_rows":  original_rows,
        "cleaned_rows":   cleaned_rows,
        "dropped_rows":   dropped,
        "columns":        df.columns.tolist(),
        "date_range":     {
            "start": df["date"].min(),
            "end":   df["date"].max(),
        },
        "crime_types":    df["crime_type"].unique().tolist(),
        "city":           city,
    }

    return df, metadata


async def save_dataset_to_db(df: pd.DataFrame, metadata: dict, filename: str, uploader_email: str, db) -> str:
    """
    Saves dataset records + metadata to MongoDB.
    Returns dataset_id string.
    """
    # Save metadata doc
    meta_doc = {
        "filename":       filename,
        "city":           metadata["city"],
        "rows":           metadata["cleaned_rows"],
        "columns":        metadata["columns"],
        "date_range":     metadata["date_range"],
        "crime_types":    metadata["crime_types"],
        "uploaded_by":    uploader_email,
        "uploaded_at":    datetime.utcnow(),
        "status":         "processed",
    }
    result = await db.datasets.insert_one(meta_doc)
    dataset_id = str(result.inserted_id)

    # Save records in batches
    records = df.to_dict(orient="records")
    for rec in records:
        rec["dataset_id"] = dataset_id

    if records:
        BATCH = 1000
        for i in range(0, len(records), BATCH):
            await db.crime_records.insert_many(records[i:i + BATCH])

    return dataset_id
