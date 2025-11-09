"""
Base LLM interface and data models.

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Optional


@dataclass
class LLMMessage:
    """
    Represents a message in a conversation.

    Attributes:
        role: Message role (system, user, assistant)
        content: Message content
        cache_control: Optional cache control for prompt caching (Anthropic)
    """
    role: str
    content: str
    cache_control: Optional[dict[str, str]] = None


@dataclass
class LLMResponse:
    """
    Represents a response from an LLM.

    Attributes:
        content: Response content
        model: Model used for generation
        usage: Token usage statistics
        cached: Whether response used cached content
        finish_reason: Reason for completion (stop, length, tool_calls, etc.)
        tool_calls: Optional list of tool/function calls made by the LLM
    """
    content: str
    model: str
    usage: dict[str, int]
    cached: bool = False
    finish_reason: str = "stop"
    tool_calls: Optional[list[dict]] = None


class BaseLLM(ABC):
    """
    Abstract base class for LLM providers.

    All LLM implementations must inherit from this class and implement
    the required methods.
    """

    def __init__(
        self,
        model: str,
        api_key: str,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        db_session=None,
        **kwargs: object
    ) -> None:
        """
        Initialize LLM client.

        Args:
            model: Model identifier
            api_key: API key for authentication
            temperature: Sampling temperature (0.0-1.0)
            max_tokens: Maximum tokens to generate
            db_session: Optional database session for token tracking
            **kwargs: Additional provider-specific parameters
        """
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.db_session = db_session
        self.kwargs = kwargs

    async def _track_usage(
        self,
        user_id: Optional[str],
        conversation_id: Optional[str],
        message_id: Optional[str],
        provider: str,
        model: str,
        usage: dict[str, int]
    ) -> None:
        """
        Track token usage in database.

        Args:
            user_id: User UUID string
            conversation_id: Conversation UUID string
            message_id: Message UUID string
            provider: LLM provider name (anthropic/openai/etc)
            model: Model name
            usage: Usage dict from LLMResponse
        """
        if not self.db_session:
            return  # No tracking if no db session

        try:
            from ..utils.token_tracker import TokenTracker
            import uuid

            tracker = TokenTracker(self.db_session)
            await tracker.track_usage(
                user_id=uuid.UUID(user_id) if user_id else None,
                conversation_id=uuid.UUID(conversation_id) if conversation_id else None,
                message_id=uuid.UUID(message_id) if message_id else None,
                provider=provider,
                model=model,
                input_tokens=usage.get("input_tokens", 0),
                output_tokens=usage.get("output_tokens", 0),
                cache_creation_tokens=usage.get("cache_creation_input_tokens", 0),
                cache_read_tokens=usage.get("cache_read_input_tokens", 0)
            )
        except Exception as e:
            # Don't fail the request if tracking fails
            import logging
            logger = logging.getLogger(__name__)
            logger.error(f"[LLM] Failed to track token usage: {e}")

    @abstractmethod
    async def generate(
        self,
        messages: list[LLMMessage],
        **kwargs: object
    ) -> LLMResponse:
        """
        Generate a response from the LLM.

        Args:
            messages: List of conversation messages
            **kwargs: Additional generation parameters

        Returns:
            LLMResponse with generated content and metadata

        Raises:
            Exception: If generation fails
        """
        pass

    @abstractmethod
    async def generate_stream(
        self,
        messages: list[LLMMessage],
        **kwargs: object
    ) -> AsyncIterator[str]:
        """
        Generate a streaming response from the LLM.

        Args:
            messages: List of conversation messages
            **kwargs: Additional generation parameters

        Yields:
            Response chunks as they become available

        Raises:
            Exception: If generation fails
        """
        yield ""

    async def generate_with_tools(
        self,
        messages: list[LLMMessage],
        tools: list[dict],
        **kwargs: object
    ) -> LLMResponse:
        """
        Generate a response with tool/function calling support.

        Default implementation calls generate() without tools.
        Providers that support function calling should override this.

        Args:
            messages: List of conversation messages
            tools: List of tool/function schemas (OpenAI format)
            **kwargs: Additional generation parameters

        Returns:
            LLMResponse with content and optional tool_calls

        Raises:
            Exception: If generation fails
        """
        # Default: fall back to regular generation without tools
        return await self.generate(messages, **kwargs)

    @property
    @abstractmethod
    def supports_caching(self) -> bool:
        """Whether this LLM supports prompt caching."""
        pass

    @property
    def supports_function_calling(self) -> bool:
        """Whether this LLM supports function/tool calling."""
        return False

    @property
    @abstractmethod
    def provider(self) -> str:
        """Provider name (anthropic, openai, together, etc.)."""
        pass
