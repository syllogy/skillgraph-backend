"""
Authentication Service - OTP verification and JWT token management.

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""
import logging
import os
import random
import uuid
from datetime import datetime, timedelta
from typing import Optional, Tuple

import jwt
from sendgrid import SendGridAPIClient
from sendgrid.helpers.mail import Mail
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ..database.models import OTPVerification, User

logger = logging.getLogger(__name__)

# JWT Configuration
SECRET_KEY = os.getenv("SECRET_KEY", "your-secret-key-for-jwt")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60 * 24 * 7  # 7 days

# SendGrid Configuration
SENDGRID_API_KEY = os.getenv("SENDGRID_API_KEY")
FROM_EMAIL = "noreply@skillgraph.live"

# OTP Configuration
OTP_EXPIRY_MINUTES = 5
OTP_LENGTH = 6


class AuthService:
    """Authentication service for OTP and JWT management."""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def send_otp(self, email: str) -> Tuple[bool, str]:
        """
        Send OTP to email address.

        Args:
            email: Email address to send OTP to

        Returns:
            Tuple of (success: bool, message: str)
        """
        try:
            # Generate 6-digit OTP
            otp_code = str(random.randint(100000, 999999))

            # Set expiration time
            expires_at = datetime.utcnow() + timedelta(minutes=OTP_EXPIRY_MINUTES)

            # Delete any existing unverified OTPs for this email
            await self.db.execute(
                select(OTPVerification).where(
                    OTPVerification.email == email,
                    OTPVerification.is_verified == False
                )
            )
            await self.db.commit()

            # Create new OTP record
            otp_record = OTPVerification(
                id=uuid.uuid4(),
                email=email,
                otp_code=otp_code,
                is_verified=False,
                expires_at=expires_at,
                created_at=datetime.utcnow()
            )
            self.db.add(otp_record)
            await self.db.commit()

            # Send OTP via SendGrid
            await self._send_otp_email(email, otp_code)

            logger.info(f"[AUTH] OTP sent to {email}")
            return True, "OTP sent successfully"

        except Exception as e:
            logger.error(f"[AUTH] Failed to send OTP to {email}: {e}")
            return False, f"Failed to send OTP: {str(e)}"

    async def verify_otp(self, email: str, otp_code: str) -> Tuple[bool, Optional[str], Optional[str]]:
        """
        Verify OTP and return JWT token if valid.

        Args:
            email: Email address
            otp_code: 6-digit OTP code

        Returns:
            Tuple of (success: bool, token: Optional[str], message: str)
        """
        try:
            # Find OTP record
            result = await self.db.execute(
                select(OTPVerification).where(
                    OTPVerification.email == email,
                    OTPVerification.otp_code == otp_code,
                    OTPVerification.is_verified == False
                ).order_by(OTPVerification.created_at.desc()).limit(1)
            )
            otp_record = result.scalar_one_or_none()

            if not otp_record:
                logger.warning(f"[AUTH] Invalid OTP for {email}")
                return False, None, "Invalid OTP"

            # Check if OTP is expired
            if datetime.utcnow() > otp_record.expires_at:
                logger.warning(f"[AUTH] Expired OTP for {email}")
                return False, None, "OTP expired"

            # Mark OTP as verified
            otp_record.is_verified = True
            await self.db.commit()

            # Find or create user
            user_result = await self.db.execute(
                select(User).where(User.email == email)
            )
            user = user_result.scalar_one_or_none()

            if not user:
                # Create new user
                user = User(
                    id=uuid.uuid4(),
                    email=email,
                    is_active=True,
                    created_at=datetime.utcnow(),
                    last_login=datetime.utcnow()
                )
                self.db.add(user)
            else:
                # Update last login
                user.last_login = datetime.utcnow()

            await self.db.commit()

            # Generate JWT token
            token = self._create_access_token({"user_id": str(user.id), "email": user.email})

            logger.info(f"[AUTH] User {email} authenticated successfully")
            return True, token, "Authentication successful"

        except Exception as e:
            logger.error(f"[AUTH] Failed to verify OTP for {email}: {e}")
            return False, None, f"Verification failed: {str(e)}"

    async def _send_otp_email(self, email: str, otp_code: str) -> None:
        """
        Send OTP email via SendGrid.

        Args:
            email: Email address
            otp_code: 6-digit OTP code
        """
        message = Mail(
            from_email=FROM_EMAIL,
            to_emails=email,
            subject="Your skillgraph login code",
            html_content=f"""
            <div style="font-family: Inter, system-ui, -apple-system, sans-serif; max-width: 600px; margin: 0 auto; padding: 40px 20px;">
                <div style="background-color: #fff9ef; border: 2px solid #2d2d2d; border-radius: 8px; padding: 32px;">
                    <h1 style="color: #2d2d2d; font-size: 24px; font-weight: bold; margin: 0 0 16px 0;">
                        your login code
                    </h1>

                    <p style="color: #4a4a4a; font-size: 16px; line-height: 1.5; margin: 0 0 24px 0;">
                        enter this code to access skillgraph:
                    </p>

                    <div style="background-color: #2d2d2d; color: #fff9ef; font-size: 32px; font-weight: bold; text-align: center; padding: 20px; border-radius: 4px; letter-spacing: 8px; margin: 0 0 24px 0;">
                        {otp_code}
                    </div>

                    <p style="color: #6a6a6a; font-size: 14px; line-height: 1.5; margin: 0;">
                        this code expires in {OTP_EXPIRY_MINUTES} minutes. if you didn't request this code, you can safely ignore this email.
                    </p>
                </div>

                <p style="color: #6a6a6a; font-size: 12px; text-align: center; margin: 24px 0 0 0;">
                    skillgraph • an agent framework that works
                </p>
            </div>
            """
        )

        sg = SendGridAPIClient(SENDGRID_API_KEY)
        response = sg.send(message)

        if response.status_code not in [200, 202]:
            raise Exception(f"SendGrid API error: {response.status_code}")

    def _create_access_token(self, data: dict) -> str:
        """
        Create JWT access token.

        Args:
            data: Data to encode in token

        Returns:
            JWT token string
        """
        to_encode = data.copy()
        expire = datetime.utcnow() + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
        to_encode.update({"exp": expire})
        encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
        return encoded_jwt

    @staticmethod
    def verify_token(token: str) -> Optional[dict]:
        """
        Verify JWT token and return payload.

        Args:
            token: JWT token string

        Returns:
            Token payload dict or None if invalid
        """
        try:
            payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
            return payload
        except jwt.ExpiredSignatureError:
            logger.warning("[AUTH] Token expired")
            return None
        except jwt.JWTError as e:
            logger.warning(f"[AUTH] Invalid token: {e}")
            return None
