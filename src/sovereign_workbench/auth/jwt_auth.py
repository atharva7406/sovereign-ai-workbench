"""JWT authentication utilities and FastAPI dependency for Sovereign AI Workbench."""

from __future__ import annotations

import hmac
import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Dict, Optional

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

JWT_ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60

# DEV-ONLY fallback secret for local development and unit tests.
# In production, always set JWT_SECRET_KEY in the environment.
_DEV_ONLY_FALLBACK_SECRET = "dev-only-insecure-jwt-secret-change-in-production"

# DEV-ONLY local demo users. Replace with a real identity store before production use.
DEMO_USERS: Dict[str, Dict[str, str]] = {
    "admin": {"password": "admin-dev-password", "role": "admin"},
    "analyst": {"password": "analyst-dev-password", "role": "analyst"},
}

_bearer_scheme = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class AuthenticatedUser:
    """Represents an authenticated user extracted from a verified JWT."""

    username: str
    role: str


def get_jwt_secret_key() -> str:
    """Return JWT_SECRET_KEY from environment or the dev-only fallback."""
    secret = os.environ.get("JWT_SECRET_KEY", "").strip()
    return secret if secret else _DEV_ONLY_FALLBACK_SECRET


def authenticate_user(username: str, password: str) -> Optional[AuthenticatedUser]:
    """Validate demo user credentials and return AuthenticatedUser if valid."""
    user_record = DEMO_USERS.get(username)
    if not user_record:
        return None
    if not hmac.compare_digest(password, user_record["password"]):
        return None
    return AuthenticatedUser(username=username, role=user_record["role"])


def create_access_token(
    username: str,
    role: str,
    expires_delta: Optional[timedelta] = None,
) -> str:
    """Create a signed HS256 JWT carrying sub, role, and exp claims."""
    expire_delta = expires_delta or timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    expire_at = datetime.now(timezone.utc) + expire_delta
    payload = {
        "sub": username,
        "role": role,
        "exp": expire_at,
    }
    return jwt.encode(payload, get_jwt_secret_key(), algorithm=JWT_ALGORITHM)


def verify_access_token(token: str) -> AuthenticatedUser:
    """Verify an HS256 JWT and return the authenticated user."""
    payload = jwt.decode(token, get_jwt_secret_key(), algorithms=[JWT_ALGORITHM])
    username = payload.get("sub")
    role = payload.get("role")
    if not isinstance(username, str) or not username or not isinstance(role, str) or not role:
        raise jwt.InvalidTokenError("Token is missing required 'sub' or 'role' claims.")
    return AuthenticatedUser(username=username, role=role)


def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer_scheme),
) -> AuthenticatedUser:
    """FastAPI dependency that validates the Bearer token and returns the user."""
    if credentials is None or credentials.scheme.lower() != "bearer" or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid Authorization Bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        return verify_access_token(credentials.credentials)
    except jwt.ExpiredSignatureError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Access token has expired.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
    except jwt.PyJWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Could not validate access token.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
