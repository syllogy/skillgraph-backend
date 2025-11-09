"""
FastAPI Dependencies

Dependency injection for agent, authentication, etc.

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""
from fastapi import Cookie, Header, HTTPException
from typing import Optional
import os

from ..agent import Agent
from ..auth.auth_service import AuthService

# Global agent instance (singleton)
_agent_instance: Optional[Agent] = None


async def get_agent() -> Agent:
    """
    Get agent instance (dependency injection).

    In production, this should be a properly managed singleton.
    For now, we initialize once and reuse.
    """
    global _agent_instance

    if _agent_instance is None:
        _agent_instance = Agent(config_path="agent.config.yml")
        await _agent_instance.initialize()

    return _agent_instance


async def get_current_user(
    token: Optional[str] = Cookie(None, alias="auth_token")
) -> str:
    """
    Get current user ID from JWT cookie.

    Args:
        token: JWT token from auth_token cookie

    Returns:
        User ID (UUID string)

    Raises:
        HTTPException: If not authenticated or invalid token
    """
    if not token:
        raise HTTPException(
            status_code=401,
            detail="Not authenticated. Please log in."
        )

    # Verify JWT token
    payload = AuthService.verify_token(token)
    if not payload:
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired token. Please log in again."
        )

    # Return user_id from token payload
    return payload.get("user_id")


async def verify_admin(user_id: str = get_current_user) -> str:
    """
    Verify user is admin.

    Used for protected endpoints (skill management, etc.).
    """
    # TODO: Check user role in database
    # For now, all users are admin in dev
    if os.getenv("ENVIRONMENT") == "development":
        return user_id

    raise HTTPException(
        status_code=403,
        detail="Admin access required"
    )
