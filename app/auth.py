from __future__ import annotations

import hashlib
import hmac
import os
from typing import Any

from fastapi import Cookie, Depends, HTTPException, status
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer

from app.config import SECRET_KEY
from app.db import db_session, row_to_dict, utc_now

SESSION_COOKIE_NAME = "uniguide_session"
SESSION_MAX_AGE = 60 * 60 * 24 * 7  # 7 days
_serializer = URLSafeTimedSerializer(SECRET_KEY, salt="uniguide-auth-v1")


def hash_password(password: str, salt: str | None = None) -> tuple[str, str]:
    if salt is None:
        salt = os.urandom(16).hex()
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000)
    return dk.hex(), salt


def verify_password(password: str, expected_hash: str, salt: str) -> bool:
    computed, _ = hash_password(password, salt)
    return hmac.compare_digest(computed, expected_hash)


def create_session_token(user_id: int, role: str) -> str:
    return _serializer.dumps({"user_id": user_id, "role": role})


def decode_session_token(token: str) -> dict[str, Any] | None:
    try:
        data = _serializer.loads(token, max_age=SESSION_MAX_AGE)
        if isinstance(data, dict) and "user_id" in data:
            return data
    except (BadSignature, SignatureExpired):
        return None
    return None


def seed_default_users() -> None:
    defaults = [
        ("student@uniguide.edu", "Aarav Rao (Student)", "user", "student123"),
        ("parent@uniguide.edu", "Meera Kulkarni (Parent)", "user", "parent123"),
        ("admin@uniguide.edu", "College Office Admin", "admin", "admin123"),
    ]
    now = utc_now()
    with db_session() as conn:
        for email, name, role, raw_pw in defaults:
            existing = conn.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone()
            if not existing:
                pw_hash, salt = hash_password(raw_pw)
                conn.execute(
                    """
                    INSERT INTO users (email, name, role, password_hash, salt, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (email, name, role, pw_hash, salt, now),
                )


def authenticate_user(email: str, password: str) -> dict[str, Any] | None:
    normalized = email.strip().lower()
    with db_session() as conn:
        row = conn.execute("SELECT * FROM users WHERE email = ?", (normalized,)).fetchone()
    user = row_to_dict(row)
    if not user:
        return None
    if not verify_password(password, user["password_hash"], user["salt"]):
        return None
    return {
        "id": user["id"],
        "email": user["email"],
        "name": user["name"],
        "role": user["role"],
    }


def register_user(email: str, name: str, password: str) -> dict[str, Any]:
    normalized = email.strip().lower()
    clean_name = name.strip()
    if not normalized or "@" not in normalized:
        raise ValueError("Please enter a valid email address.")
    if len(clean_name) < 2:
        raise ValueError("Please enter your full name.")
    if len(password) < 6:
        raise ValueError("Password must be at least 6 characters.")

    pw_hash, salt = hash_password(password)
    now = utc_now()
    with db_session() as conn:
        existing = conn.execute("SELECT id FROM users WHERE email = ?", (normalized,)).fetchone()
        if existing:
            raise ValueError("An account with this email already exists.")
        cur = conn.execute(
            """
            INSERT INTO users (email, name, role, password_hash, salt, created_at)
            VALUES (?, ?, 'user', ?, ?, ?)
            """,
            (normalized, clean_name, pw_hash, salt, now),
        )
        user_id = cur.lastrowid
    return {
        "id": user_id,
        "email": normalized,
        "name": clean_name,
        "role": "user",
    }


def get_current_user(
    uniguide_session: str | None = Cookie(default=None),
) -> dict[str, Any]:
    if not uniguide_session:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Please sign in.",
        )
    payload = decode_session_token(uniguide_session)
    if not payload:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session expired or invalid. Please sign in again.",
        )
    with db_session() as conn:
        row = conn.execute(
            "SELECT id, email, name, role FROM users WHERE id = ?",
            (payload["user_id"],),
        ).fetchone()
    user = row_to_dict(row)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account not found.",
        )
    return user


def require_admin(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    if user.get("role") != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin privileges required to manage documents.",
        )
    return user
