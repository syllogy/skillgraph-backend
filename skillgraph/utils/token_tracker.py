"""
Token Usage Tracker - Records LLM API token usage per user.

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""
import logging
import uuid
from datetime import datetime
from typing import Optional

from sqlalchemy.ext.asyncio import AsyncSession

from ..database.models import TokenUsage

logger = logging.getLogger(__name__)


class TokenTracker:
    """Track token usage for LLM API calls."""

    # Pricing per 1M tokens (USD)
    PRICING = {
        "anthropic": {
            "claude-3-5-sonnet-20241022": {
                "input": 3.00,
                "output": 15.00,
                "cache_write": 3.75,
                "cache_read": 0.30,
            },
            "claude-3-5-haiku-20241022": {
                "input": 1.00,
                "output": 5.00,
                "cache_write": 1.25,
                "cache_read": 0.10,
            },
            "claude-3-opus-20240229": {
                "input": 15.00,
                "output": 75.00,
                "cache_write": 18.75,
                "cache_read": 1.50,
            },
        },
        "together": {
            "meta-llama/Llama-3.3-70B-Instruct-Turbo": {
                "input": 0.88,
                "output": 0.88,
            },
            "Qwen/QwQ-32B-Preview": {
                "input": 0.80,
                "output": 0.80,
            },
        },
        "openai": {
            "gpt-4o": {
                "input": 2.50,
                "output": 10.00,
            },
            "gpt-4o-mini": {
                "input": 0.150,
                "output": 0.600,
            },
        },
    }

    def __init__(self, db: AsyncSession):
        self.db = db

    async def track_usage(
        self,
        user_id: uuid.UUID,
        conversation_id: Optional[uuid.UUID],
        message_id: Optional[uuid.UUID],
        provider: str,
        model: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cache_creation_tokens: int = 0,
        cache_read_tokens: int = 0,
    ) -> None:
        """
        Track token usage for an LLM API call.

        Args:
            user_id: User UUID
            conversation_id: Conversation UUID (optional)
            message_id: Message UUID (optional)
            provider: LLM provider (anthropic/openai/together)
            model: Model name
            input_tokens: Input tokens used
            output_tokens: Output tokens used
            cache_creation_tokens: Cache creation tokens (Anthropic only)
            cache_read_tokens: Cache read tokens (Anthropic only)
        """
        try:
            # Calculate cost
            total_cost = self._calculate_cost(
                provider,
                model,
                input_tokens,
                output_tokens,
                cache_creation_tokens,
                cache_read_tokens,
            )

            # Create usage record
            usage_record = TokenUsage(
                id=uuid.uuid4(),
                user_id=user_id,
                conversation_id=conversation_id,
                message_id=message_id,
                provider=provider,
                model=model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cache_creation_tokens=cache_creation_tokens,
                cache_read_tokens=cache_read_tokens,
                total_cost=total_cost,
                created_at=datetime.utcnow(),
            )

            self.db.add(usage_record)
            await self.db.commit()

            logger.info(
                f"[TOKEN_TRACKER] Recorded usage: {provider}/{model} "
                f"in={input_tokens} out={output_tokens} cache_write={cache_creation_tokens} "
                f"cache_read={cache_read_tokens} cost=${total_cost:.4f}"
            )

        except Exception as e:
            logger.error(f"[TOKEN_TRACKER] Failed to track usage: {e}")
            # Don't raise - token tracking should not break the app

    def _calculate_cost(
        self,
        provider: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cache_creation_tokens: int,
        cache_read_tokens: int,
    ) -> float:
        """
        Calculate total cost in USD.

        Args:
            provider: LLM provider
            model: Model name
            input_tokens: Input tokens
            output_tokens: Output tokens
            cache_creation_tokens: Cache creation tokens
            cache_read_tokens: Cache read tokens

        Returns:
            Total cost in USD
        """
        try:
            pricing = self.PRICING.get(provider, {}).get(model)
            if not pricing:
                logger.warning(f"[TOKEN_TRACKER] No pricing for {provider}/{model}")
                return 0.0

            cost = 0.0

            # Input tokens
            cost += (input_tokens / 1_000_000) * pricing.get("input", 0)

            # Output tokens
            cost += (output_tokens / 1_000_000) * pricing.get("output", 0)

            # Cache creation (Anthropic only)
            if cache_creation_tokens > 0:
                cost += (cache_creation_tokens / 1_000_000) * pricing.get(
                    "cache_write", 0
                )

            # Cache read (Anthropic only)
            if cache_read_tokens > 0:
                cost += (cache_read_tokens / 1_000_000) * pricing.get("cache_read", 0)

            return round(cost, 6)

        except Exception as e:
            logger.error(f"[TOKEN_TRACKER] Failed to calculate cost: {e}")
            return 0.0

    async def get_user_usage_summary(
        self, user_id: uuid.UUID, days: int = 30
    ) -> dict:
        """
        Get token usage summary for a user.

        Args:
            user_id: User UUID
            days: Number of days to look back

        Returns:
            Dictionary with usage statistics
        """
        from sqlalchemy import select, func
        from datetime import timedelta

        since = datetime.utcnow() - timedelta(days=days)

        result = await self.db.execute(
            select(
                func.sum(TokenUsage.input_tokens).label("total_input"),
                func.sum(TokenUsage.output_tokens).label("total_output"),
                func.sum(TokenUsage.cache_creation_tokens).label("total_cache_write"),
                func.sum(TokenUsage.cache_read_tokens).label("total_cache_read"),
                func.sum(TokenUsage.total_cost).label("total_cost"),
                func.count(TokenUsage.id).label("total_calls"),
            ).where(
                TokenUsage.user_id == user_id, TokenUsage.created_at >= since
            )
        )

        row = result.one()

        return {
            "user_id": str(user_id),
            "period_days": days,
            "total_input_tokens": row.total_input or 0,
            "total_output_tokens": row.total_output or 0,
            "total_cache_write_tokens": row.total_cache_write or 0,
            "total_cache_read_tokens": row.total_cache_read or 0,
            "total_cost_usd": float(row.total_cost or 0),
            "total_api_calls": row.total_calls or 0,
        }
