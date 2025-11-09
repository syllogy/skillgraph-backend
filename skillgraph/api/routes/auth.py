"""
Authentication API routes.

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""
import logging
from typing import Optional

from fastapi import APIRouter, Cookie, Depends, HTTPException, Response
from pydantic import BaseModel, EmailStr
from sqlalchemy.ext.asyncio import AsyncSession

from ...auth.auth_service import AuthService
from ...database.connection import db_manager

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/auth", tags=["authentication"])


# Request/Response Models
class SendOTPRequest(BaseModel):
    email: EmailStr


class SendOTPResponse(BaseModel):
    success: bool
    message: str


class VerifyOTPRequest(BaseModel):
    email: EmailStr
    otp_code: str


class VerifyOTPResponse(BaseModel):
    success: bool
    message: str
    user_id: Optional[str] = None


class LogoutResponse(BaseModel):
    success: bool
    message: str


class MeResponse(BaseModel):
    user_id: str
    email: str
    authenticated: bool


# Dependency to get database session
async def get_db() -> AsyncSession:
    async with db_manager.get_session() as session:
        yield session


# Dependency to get current user from cookie
async def get_current_user(
    token: Optional[str] = Cookie(None, alias="auth_token"),
    db: AsyncSession = Depends(get_db)
) -> dict:
    """Get current user from JWT cookie."""
    if not token:
        raise HTTPException(status_code=401, detail="Not authenticated")

    payload = AuthService.verify_token(token)
    if not payload:
        raise HTTPException(status_code=401, detail="Invalid or expired token")

    return payload


@router.post("/send-otp", response_model=SendOTPResponse)
async def send_otp(
    request: SendOTPRequest,
    db: AsyncSession = Depends(get_db)
):
    """
    Send OTP to email address.

    Flow:
    1. Generate 6-digit OTP
    2. Store in database with expiration (5 minutes)
    3. Send via SendGrid email
    """
    auth_service = AuthService(db)
    success, message = await auth_service.send_otp(request.email)

    if not success:
        raise HTTPException(status_code=500, detail=message)

    return SendOTPResponse(success=True, message=message)


@router.post("/verify-otp", response_model=VerifyOTPResponse)
async def verify_otp(
    request: VerifyOTPRequest,
    response: Response,
    db: AsyncSession = Depends(get_db)
):
    """
    Verify OTP and set auth cookie.

    Flow:
    1. Verify OTP code
    2. Find or create user
    3. Generate JWT token
    4. Set secure HTTP-only cookie
    """
    auth_service = AuthService(db)
    success, token, message = await auth_service.verify_otp(request.email, request.otp_code)

    if not success:
        raise HTTPException(status_code=400, detail=message)

    # Set JWT token in HTTP-only cookie
    # Use SameSite=None for cross-domain cookies (frontend on different domain)
    response.set_cookie(
        key="auth_token",
        value=token,
        httponly=True,
        secure=True,  # Required for SameSite=None
        samesite="none",  # Allow cross-domain cookies
        max_age=60 * 60 * 24 * 7,  # 7 days
        path="/"
    )

    # Decode token to get user_id
    payload = AuthService.verify_token(token)

    logger.info(f"[AUTH] User {request.email} logged in successfully")

    return VerifyOTPResponse(
        success=True,
        message=message,
        user_id=payload["user_id"]
    )


@router.post("/logout", response_model=LogoutResponse)
async def logout(response: Response):
    """
    Logout user by clearing auth cookie.
    """
    response.delete_cookie(key="auth_token", path="/")
    logger.info("[AUTH] User logged out")

    return LogoutResponse(success=True, message="Logged out successfully")


@router.get("/me", response_model=MeResponse)
async def get_me(user: dict = Depends(get_current_user)):
    """
    Get current authenticated user info.
    """
    return MeResponse(
        user_id=user["user_id"],
        email=user["email"],
        authenticated=True
    )
