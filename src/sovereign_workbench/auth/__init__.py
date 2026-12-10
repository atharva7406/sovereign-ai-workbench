"""Authentication module for Sovereign AI Workbench."""

from sovereign_workbench.auth.jwt_auth import (
    DEMO_USERS,
    AuthenticatedUser,
    authenticate_user,
    create_access_token,
    get_current_user,
    verify_access_token,
)

__all__ = [
    "AuthenticatedUser",
    "DEMO_USERS",
    "authenticate_user",
    "create_access_token",
    "get_current_user",
    "verify_access_token",
]
