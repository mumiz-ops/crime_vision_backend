from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import settings
from app.db.database import connect_db, disconnect_db
from app.api.routes import auth, datasets, ml, alerts

app = FastAPI(
    title="Crime Vision 2.0 API",
    description="AI-driven crime intelligence backend — UCP FYP S26CS054",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── CORS ──
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Lifecycle ──
@app.on_event("startup")
async def startup():
    await connect_db()

@app.on_event("shutdown")
async def shutdown():
    await disconnect_db()

# ── Routes ──
app.include_router(auth.router)
app.include_router(datasets.router)
app.include_router(ml.router)
app.include_router(alerts.router)

@app.get("/", tags=["Health"])
async def root():
    return {
        "project": "Crime Vision 2.0",
        "status":  "running",
        "version": "2.0.0",
        "docs":    "/docs",
    }

@app.get("/health", tags=["Health"])
async def health():
    return {"status": "ok"}
