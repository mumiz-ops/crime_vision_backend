"""Unit tests: password hashing, JWT and role guard (app/core/security.py)"""
import asyncio
from datetime import timedelta
import pytest
from fastapi import HTTPException
from app.core.security import (
    hash_password, verify_password, create_access_token, decode_token, require_roles,
)


def test_hash_is_not_plain_text_and_verifies():
    h = hash_password("S3cret!pass")
    assert h != "S3cret!pass"
    assert verify_password("S3cret!pass", h)


def test_wrong_password_is_rejected():
    assert not verify_password("wrong", hash_password("right"))


def test_same_password_gives_different_hashes():
    assert hash_password("abc12345") != hash_password("abc12345")


def test_token_round_trip_keeps_subject():
    token = create_access_token({"sub": "a@b.com"})
    assert decode_token(token)["sub"] == "a@b.com"


def test_expired_token_is_rejected():
    token = create_access_token({"sub": "a@b.com"}, timedelta(seconds=-5))
    with pytest.raises(HTTPException) as e:
        decode_token(token)
    assert e.value.status_code == 401


def test_garbage_token_is_rejected():
    with pytest.raises(HTTPException) as e:
        decode_token("not.a.token")
    assert e.value.status_code == 401


def _call_guard(role, allowed):
    guard = require_roles(*allowed)
    return asyncio.run(guard(current_user={"role": role}))


def test_role_guard_allows_permitted_role():
    assert _call_guard("Analyst", ["Admin", "Analyst"])["role"] == "Analyst"


def test_role_guard_blocks_viewer_with_403():
    with pytest.raises(HTTPException) as e:
        _call_guard("Viewer", ["Admin", "Analyst"])
    assert e.value.status_code == 403
