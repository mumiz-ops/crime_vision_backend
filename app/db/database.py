from motor.motor_asyncio import AsyncIOMotorClient
from app.core.config import settings

client: AsyncIOMotorClient = None
db = None


async def connect_db():
    global client, db
    client = AsyncIOMotorClient(settings.MONGODB_URL)
    db = client.crime_vision
    # Create indexes
    await db.users.create_index("email", unique=True)
    await db.datasets.create_index("uploaded_at")
    await db.predictions.create_index([("city", 1), ("created_at", -1)])
    await db.anomalies.create_index([("city", 1), ("detected_at", -1)])
    print("✅ Connected to MongoDB Atlas")


async def disconnect_db():
    global client
    if client:
        client.close()
        print("🔌 Disconnected from MongoDB")
