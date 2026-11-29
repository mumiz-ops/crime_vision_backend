from fastapi import APIRouter, HTTPException, Depends, status
from datetime import timedelta

from app.schemas.auth import UserRegister, UserLogin, Token, UserOut
from app.core.security import hash_password, verify_password, create_access_token, get_current_user
from app.core.config import settings
from app.db.database import db as _db

router = APIRouter(prefix="/api/auth", tags=["Auth"])


def get_db():
    from app.db.database import db
    return db


@router.post("/register", response_model=UserOut, status_code=201)
async def register(body: UserRegister):
    database = get_db()
    existing = await database.users.find_one({"email": body.email})
    if existing:
        raise HTTPException(status_code=400, detail="Email already registered")
    user_doc = {
        "name":     body.name,
        "email":    body.email,
        "password": hash_password(body.password),
        "role":     body.role.value,
    }
    await database.users.insert_one(user_doc)
    return UserOut(name=body.name, email=body.email, role=body.role.value)


@router.post("/login", response_model=Token)
async def login(body: UserLogin):
    database = get_db()
    user = await database.users.find_one({"email": body.email})
    if not user or not verify_password(body.password, user["password"]):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password")
    token = create_access_token(
        data={"sub": user["email"], "role": user["role"]},
        expires_delta=timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES),
    )
    return Token(access_token=token, role=user["role"], name=user["name"])


@router.get("/me", response_model=UserOut)
async def me(current_user=Depends(get_current_user)):
    return UserOut(name=current_user["name"], email=current_user["email"], role=current_user["role"])
