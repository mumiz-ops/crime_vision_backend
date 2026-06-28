from fastapi import APIRouter, UploadFile, File, Form, Depends, HTTPException
from typing import List
from bson import ObjectId

from app.core.security import require_roles
from app.schemas.ml import UploadResponse
from app.services.dataset import preprocess_csv, save_dataset_to_db
from app.db.database import db

router = APIRouter(prefix="/api/datasets", tags=["Datasets"])

MAX_FILE_SIZE = 50 * 1024 * 1024  # 50 MB


@router.post("/upload", response_model=UploadResponse, status_code=201)
async def upload_dataset(
    file: UploadFile = File(...),
    city: str = Form(...),
    current_user=Depends(require_roles("Admin", "Analyst")),
):
    if not file.filename.endswith(".csv"):
        raise HTTPException(400, "Only CSV files are accepted")

    content = await file.read()
    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(400, "File exceeds 50 MB limit")

    try:
        df, metadata = preprocess_csv(content, city)
    except ValueError as e:
        raise HTTPException(422, str(e))

    dataset_id = await save_dataset_to_db(
        df, metadata, file.filename, current_user["email"], db
    )

    return UploadResponse(
        dataset_id=dataset_id,
        filename=file.filename,
        rows=metadata["cleaned_rows"],
        columns=metadata["columns"],
        city=city,
        uploaded_at=__import__("datetime").datetime.utcnow(),
        status="processed",
    )


@router.get("/", tags=["Datasets"])
async def list_datasets(current_user=Depends(require_roles("Admin", "Analyst"))):
    cursor = db.datasets.find({}, {"_id": 1, "filename": 1, "city": 1, "rows": 1,
                                    "uploaded_at": 1, "status": 1})\
                        .sort("uploaded_at", -1).limit(20)
    datasets = []
    async for doc in cursor:
        doc["id"] = str(doc.pop("_id"))
        datasets.append(doc)
    return datasets


@router.get("/{dataset_id}", tags=["Datasets"])
async def get_dataset(dataset_id: str, current_user=Depends(require_roles("Admin", "Analyst"))):
    doc = await db.datasets.find_one({"_id": ObjectId(dataset_id)})
    if not doc:
        raise HTTPException(404, "Dataset not found")
    doc["id"] = str(doc.pop("_id"))
    return doc
