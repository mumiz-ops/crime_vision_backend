import certifi
from motor.motor_asyncio import AsyncIOMotorClient
from app.core.config import settings

client: AsyncIOMotorClient = None
_db = None


class _LazyDB:
    """Resolves to the real database at access time, so modules that did
    `from app.db.database import db` before startup still work."""

    def __getattr__(self, name):
        if _db is None:
            raise RuntimeError("Database not connected yet")
        return getattr(_db, name)

    def __getitem__(self, name):
        if _db is None:
            raise RuntimeError("Database not connected yet")
        return _db[name]


db = _LazyDB()


async def connect_db():
    global client, _db
    client = AsyncIOMotorClient(settings.MONGODB_URL, tlsCAFile=certifi.where())
    _db = client.get_database("crime_vision")
    # Create indexes
    await _db.users.create_index("email", unique=True)
    await _db.datasets.create_index("uploaded_at")
    await _db.predictions.create_index([("city", 1), ("created_at", -1)])
    await _db.anomalies.create_index([("city", 1), ("detected_at", -1)])
    print("✅ Connected to MongoDB Atlas")


async def disconnect_db():
    global client
    if client:
        client.close()
        print("🔌 Disconnected from MongoDB")
