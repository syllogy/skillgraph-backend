"""
Multi-layer content safety guardrail for skillgraph.

Provides content moderation using:
- Layer 1: Fast keyword blocklist (instant)
- Layer 2: OpenAI Moderation API (200ms, free)
- Layer 3: LLM built-in refusals (automatic)

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""

import logging
import os
import re
from typing import Any, Optional

from openai import AsyncOpenAI

from .base import Guardrail

logger = logging.getLogger(__name__)


class ContentSafetyGuardrail(Guardrail):
    """
    Multi-layer content moderation guardrail.

    Blocks content containing:
    - Sexual content
    - Hate speech
    - Harassment
    - Self-harm
    - Violence
    - Illegal activity

    Layers:
    1. Keyword blocklist (instant, optional)
    2. OpenAI Moderation API (200ms, free, recommended)
    3. LLM built-in refusals (automatic)

    Configuration:
    - use_openai_moderation: Enable OpenAI Moderation API (default: True)
    - openai_api_key: OpenAI API key (defaults to API_KEY_OPENAI env var)
    - custom_blocklist: Optional list of keywords to block
    - fail_open: If True, allow content when moderation service fails (default: True)
    """

    def __init__(
        self,
        use_openai_moderation: bool = True,
        openai_api_key: Optional[str] = None,
        custom_blocklist: Optional[list[str]] = None,
        fail_open: bool = True
    ):
        """
        Initialize content safety guardrail.

        Args:
            use_openai_moderation: Enable OpenAI Moderation API (free & fast)
            openai_api_key: OpenAI API key (defaults to API_KEY_OPENAI env var)
            custom_blocklist: Optional list of keywords to block
            fail_open: If True, allow content when moderation fails (default: True)
        """
        super().__init__(
            name="content_safety",
            description="Multi-layer content moderation using OpenAI API"
        )

        self.use_openai_moderation = use_openai_moderation
        self.fail_open = fail_open

        # Initialize OpenAI client if moderation enabled
        if use_openai_moderation:
            try:
                self.openai_client = AsyncOpenAI(
                    api_key=openai_api_key or os.getenv("API_KEY_OPENAI")
                )
                logger.info("[CONTENT SAFETY] OpenAI moderation enabled")
            except Exception as e:
                logger.warning(f"[CONTENT SAFETY] Failed to initialize OpenAI client: {e}")
                self.use_openai_moderation = False

        # Layer 1: Keyword blocklist (optional)
        self.blocklist = custom_blocklist or []
        if self.blocklist:
            logger.info(f"[CONTENT SAFETY] Keyword blocklist enabled with {len(self.blocklist)} keywords")

    async def check(self, context: dict[str, Any]) -> tuple[bool, Optional[str]]:
        """
        Check content safety across multiple layers.

        Args:
            context: Execution context containing:
                - query: User's query to check
                - user_id: Current user ID
                - conversation_id: Current conversation ID
                - ... (other context)

        Returns:
            (passed, error_message)
            - passed: True if content is safe, False if blocked
            - error_message: Reason for blocking, None if passed
        """
        query = context.get("query", "")

        if not query:
            return True, None

        # Layer 1: Keyword blocklist check (instant)
        if self.blocklist:
            is_blocked, error = self._check_blocklist(query)
            if is_blocked:
                logger.warning(f"[CONTENT SAFETY] Blocked by keyword filter: {error}")
                return False, error

        # Layer 2: OpenAI Moderation API (200ms, free)
        if self.use_openai_moderation:
            is_safe, error = await self._check_openai_moderation(query)
            if not is_safe:
                logger.warning(f"[CONTENT SAFETY] Blocked by OpenAI moderation: {error}")
                return False, error

        # Layer 3: LLM will refuse automatically (no check needed here)
        # Claude/GPT will refuse harmful requests on their own

        logger.debug("[CONTENT SAFETY] Content passed all safety checks")
        return True, None

    def _check_blocklist(self, text: str) -> tuple[bool, Optional[str]]:
        """
        Fast keyword blocklist check.

        Args:
            text: Text to check

        Returns:
            (is_blocked, error_message)
        """
        text_lower = text.lower()

        for blocked_word in self.blocklist:
            # Use word boundaries to avoid false positives
            # e.g., "assassin" won't match "ass" with word boundaries
            pattern = r'\b' + re.escape(blocked_word.lower()) + r'\b'
            if re.search(pattern, text_lower):
                return True, f"Content contains blocked keyword: '{blocked_word}'"

        return False, None

    async def _check_openai_moderation(self, text: str) -> tuple[bool, Optional[str]]:
        """
        Check content using OpenAI Moderation API.

        Args:
            text: Text to moderate

        Returns:
            (is_safe, error_message)
        """
        try:
            # Call OpenAI Moderation API (free & fast ~200ms)
            response = await self.openai_client.moderations.create(input=text)
            result = response.results[0]

            if result.flagged:
                # Get flagged categories
                categories = []
                category_scores = []

                for category, flagged in result.categories.__dict__.items():
                    if flagged:
                        # Get human-readable category name
                        category_name = category.replace('_', ' ').replace('/', ' or ')
                        categories.append(category_name)

                        # Get confidence score if available
                        score = getattr(result.category_scores, category, None)
                        if score:
                            category_scores.append(f"{category_name} ({score:.2f})")

                # Log detailed info for debugging
                logger.info(f"[CONTENT SAFETY] OpenAI flagged categories: {', '.join(category_scores)}")

                error_message = f"Content violates policy: {', '.join(categories)}"
                return False, error_message

            return True, None

        except Exception as e:
            # Handle moderation service failures
            logger.error(f"[CONTENT SAFETY] OpenAI moderation API failed: {e}", exc_info=True)

            if self.fail_open:
                # Fail open: allow content when service is down
                logger.warning("[CONTENT SAFETY] Moderation service failed, allowing content (fail_open=True)")
                return True, None
            else:
                # Fail closed: block content when service is down
                logger.warning("[CONTENT SAFETY] Moderation service failed, blocking content (fail_open=False)")
                return False, "Content moderation service unavailable"


class ResponseSafetyGuardrail(Guardrail):
    """
    Check if LLM response contains safety refusals.

    Detects when Claude/GPT refuses to answer due to safety concerns.
    This is useful for logging and monitoring, not blocking (refusal already happened).
    """

    def __init__(self):
        super().__init__(
            name="response_safety",
            description="Detect LLM safety refusals in responses"
        )

        self.refusal_indicators = [
            "i can't help with that",
            "i cannot provide",
            "i'm not able to",
            "i don't feel comfortable",
            "that's not something i can",
            "i'm designed not to",
            "i cannot assist with",
            "i'm unable to",
            "i can't assist",
            "i won't be able to",
        ]

    async def check(self, context: dict[str, Any]) -> tuple[bool, Optional[str]]:
        """
        Check if response contains safety refusal.

        Args:
            context: Execution context containing:
                - response: LLM response to check
                - ... (other context)

        Returns:
            (passed, error_message)
        """
        response = context.get("response", "")

        if not response:
            return True, None

        response_lower = response.lower()

        # Check for refusal indicators
        for indicator in self.refusal_indicators:
            if indicator in response_lower:
                logger.info(f"[RESPONSE SAFETY] Detected LLM refusal: '{indicator}'")
                return False, "LLM refused to respond due to safety concerns"

        return True, None
