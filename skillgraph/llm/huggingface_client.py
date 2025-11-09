"""
HuggingFace Inference API client for open-source models.

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""

from collections.abc import AsyncIterator
from typing import Optional

from huggingface_hub import AsyncInferenceClient, InferenceClient  # type: ignore[import-untyped]

from .base import BaseLLM, LLMMessage, LLMResponse


class HuggingFaceLLM(BaseLLM):
    """
    HuggingFace Inference API implementation for open-source models.

    Supports Qwen, Mistral, Llama, and other open-source models via
    HuggingFace Inference API or Inference Endpoints.
    """

    def __init__(
        self,
        model: str,
        api_key: str,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        base_url: Optional[str] = None,  # For custom inference endpoints
        **kwargs: object
    ) -> None:
        """
        Initialize HuggingFace client.

        Args:
            model: HuggingFace model ID (e.g., Qwen/Qwen2.5-0.5B-Instruct)
            api_key: HuggingFace API token
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            base_url: Optional custom inference endpoint URL
            **kwargs: Additional parameters
        """
        super().__init__(model, api_key, temperature, max_tokens, **kwargs)
        self.base_url = base_url

        # Create HuggingFace client
        self.client: AsyncInferenceClient = AsyncInferenceClient(  # type: ignore[misc]
            model=model if not base_url else None,
            token=api_key,
            base_url=base_url,
        )
        self._sync_client: Optional[InferenceClient] = None

    @property
    def sync_client(self) -> InferenceClient:
        """Lazy-load synchronous client."""
        if self._sync_client is None:
            self._sync_client = InferenceClient(
                model=self.model if not self.base_url else None,
                token=self.api_key,
                base_url=self.base_url,
            )
        return self._sync_client

    async def generate(
        self,
        messages: list[LLMMessage],
        **kwargs: object
    ) -> LLMResponse:
        """
        Generate a response from HuggingFace.

        Args:
            messages: List of conversation messages
            **kwargs: Additional generation parameters

        Returns:
            LLMResponse with generated content and metadata
        """
        # Convert messages to chat format
        hf_messages = self._convert_messages(messages)

        # Prepare parameters
        max_tokens_val = kwargs.get("max_tokens", self.max_tokens) or self.max_tokens
        temperature_val = kwargs.get("temperature", self.temperature) or self.temperature

        # Make API call
        response = await self.client.chat_completion(  # type: ignore[misc]
            messages=hf_messages,
            max_tokens=max_tokens_val,
            temperature=temperature_val,
        )

        # Extract content and usage
        content = response.choices[0].message.content or ""  # type: ignore[misc]
        usage: dict[str, int] = {
            "input_tokens": getattr(response.usage, "prompt_tokens", 0) if response.usage else 0,  # type: ignore[misc]
            "output_tokens": getattr(response.usage, "completion_tokens", 0) if response.usage else 0,  # type: ignore[misc]
            "total_tokens": getattr(response.usage, "total_tokens", 0) if response.usage else 0,  # type: ignore[misc]
        }

        # Track token usage if context provided
        tracking_context = kwargs.get("tracking_context", {})
        if tracking_context:
            await self._track_usage(
                user_id=tracking_context.get("user_id"),
                conversation_id=tracking_context.get("conversation_id"),
                message_id=tracking_context.get("message_id"),
                provider="huggingface",
                model=self.model,
                usage=usage
            )

        return LLMResponse(
            content=content,
            model=self.model,
            usage=usage,
            cached=False,
            finish_reason=getattr(response.choices[0], "finish_reason", "stop") or "stop",  # type: ignore[misc]
        )

    async def generate_stream(
        self,
        messages: list[LLMMessage],
        **kwargs: object
    ) -> AsyncIterator[str]:
        """
        Generate a streaming response from HuggingFace.

        Args:
            messages: List of conversation messages
            **kwargs: Additional generation parameters

        Yields:
            Response text chunks as they become available
        """
        # Convert messages to chat format
        hf_messages = self._convert_messages(messages)

        # Prepare parameters
        max_tokens_val = kwargs.get("max_tokens", self.max_tokens) or self.max_tokens
        temperature_val = kwargs.get("temperature", self.temperature) or self.temperature

        # Stream response
        stream = await self.client.chat_completion(  # type: ignore[misc]
            messages=hf_messages,
            max_tokens=max_tokens_val,
            temperature=temperature_val,
            stream=True,
        )

        # Track usage from final chunk
        final_usage = None
        final_model = self.model

        async for chunk in stream:  # type: ignore[misc]
            if chunk.choices and len(chunk.choices) > 0:
                if chunk.choices[0].delta.content:  # type: ignore[misc]
                    yield chunk.choices[0].delta.content  # type: ignore[misc]

            # Capture usage from final chunk (if available)
            if hasattr(chunk, 'usage') and chunk.usage:  # type: ignore[misc]
                final_usage = {
                    "input_tokens": getattr(chunk.usage, "prompt_tokens", 0),  # type: ignore[misc]
                    "output_tokens": getattr(chunk.usage, "completion_tokens", 0),  # type: ignore[misc]
                    "total_tokens": getattr(chunk.usage, "total_tokens", 0),  # type: ignore[misc]
                }
            if hasattr(chunk, 'model') and chunk.model:  # type: ignore[misc]
                final_model = chunk.model  # type: ignore[misc]

        # Track token usage if context provided
        if final_usage:
            tracking_context = kwargs.get("tracking_context", {})
            if tracking_context:
                await self._track_usage(
                    user_id=tracking_context.get("user_id"),
                    conversation_id=tracking_context.get("conversation_id"),
                    message_id=tracking_context.get("message_id"),
                    provider="huggingface",
                    model=final_model,
                    usage=final_usage
                )

    def _convert_messages(self, messages: list[LLMMessage]) -> list[dict[str, str]]:
        """
        Convert LLMMessage objects to HuggingFace format.

        Args:
            messages: List of LLMMessage objects

        Returns:
            List of message dicts in HuggingFace format
        """
        return [
            {
                "role": msg.role,
                "content": msg.content,
            }
            for msg in messages
        ]

    @property
    def supports_caching(self) -> bool:
        """HuggingFace does not support prompt caching."""
        return False

    @property
    def provider(self) -> str:
        """Provider is HuggingFace."""
        return "huggingface"

    @property
    def supports_function_calling(self) -> bool:
        """
        HuggingFace models generally do not support function calling natively.
        This would require custom implementation per model.
        """
        return False

    async def generate_with_tools(
        self,
        messages: list[LLMMessage],
        tools: list[dict],
        **kwargs: object
    ) -> LLMResponse:
        """
        Generate a response with tool/function calling support.

        Note: Most HuggingFace models do not natively support function calling.
        This falls back to regular generation.

        Args:
            messages: List of conversation messages
            tools: List of tool/function schemas (ignored)
            **kwargs: Additional generation parameters

        Returns:
            LLMResponse with content (no tool_calls)
        """
        import logging
        logger = logging.getLogger(__name__)

        logger.warning(f"[HUGGINGFACE TOOLS] Model {self.model} does not support native tool calling. Falling back to regular generation.")
        return await self.generate(messages, **kwargs)
