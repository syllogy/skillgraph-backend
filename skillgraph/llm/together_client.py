"""
Together AI LLM client.

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""

import json
import logging
from collections.abc import AsyncIterator

from together import AsyncTogether, Together  # type: ignore[import-untyped]

from .base import BaseLLM, LLMMessage, LLMResponse

logger = logging.getLogger(__name__)


class TogetherLLM(BaseLLM):
    """
    Together AI LLM implementation.

    Supports Llama, Mixtral, and other open-source models via Together AI.
    """

    def __init__(
        self,
        model: str,
        api_key: str,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        **kwargs: object
    ) -> None:
        """
        Initialize Together AI client.

        Args:
            model: Together model identifier (e.g., meta-llama/Llama-3.3-70B-Instruct)
            api_key: Together API key
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            **kwargs: Additional parameters
        """
        super().__init__(model, api_key, temperature, max_tokens, **kwargs)
        self.client = AsyncTogether(api_key=api_key)
        self._sync_client: Together | None = None

    @property
    def sync_client(self) -> Together:
        """Lazy-load synchronous client."""
        if self._sync_client is None:
            self._sync_client = Together(api_key=self.api_key)
        return self._sync_client

    async def generate(
        self,
        messages: list[LLMMessage],
        **kwargs: object
    ) -> LLMResponse:
        """
        Generate a response from Together AI.

        Args:
            messages: List of conversation messages
            **kwargs: Additional generation parameters

        Returns:
            LLMResponse with generated content and metadata
        """
        # Convert messages to Together format
        together_messages = self._convert_messages(messages)

        # Prepare request parameters
        request_params = {
            "model": self.model,
            "messages": together_messages,
            "max_tokens": kwargs.get("max_tokens", self.max_tokens),
            "temperature": kwargs.get("temperature", self.temperature),
        }

        # Make API call
        response = await self.client.chat.completions.create(**request_params)

        # Extract usage statistics
        usage: dict[str, int] = {
            "input_tokens": response.usage.prompt_tokens if response.usage else 0,
            "output_tokens": response.usage.completion_tokens if response.usage else 0,
            "total_tokens": response.usage.total_tokens if response.usage else 0,
        }

        # Track token usage if context provided
        tracking_context = kwargs.get("tracking_context", {})
        if tracking_context:
            await self._track_usage(
                user_id=tracking_context.get("user_id"),
                conversation_id=tracking_context.get("conversation_id"),
                message_id=tracking_context.get("message_id"),
                provider="together",
                model=response.model,
                usage=usage
            )

        return LLMResponse(
            content=response.choices[0].message.content or "",
            model=response.model,
            usage=usage,
            cached=False,
            finish_reason=response.choices[0].finish_reason or "stop",
        )

    async def generate_stream(
        self,
        messages: list[LLMMessage],
        **kwargs: object
    ) -> AsyncIterator[str]:
        """
        Generate a streaming response from Together AI.

        Args:
            messages: List of conversation messages
            **kwargs: Additional generation parameters

        Yields:
            Response text chunks as they become available
        """
        # Convert messages to Together format
        together_messages = self._convert_messages(messages)

        # Prepare request parameters
        request_params = {
            "model": self.model,
            "messages": together_messages,
            "max_tokens": kwargs.get("max_tokens", self.max_tokens),
            "temperature": kwargs.get("temperature", self.temperature),
            "stream": True,
        }

        # LOG FULL API REQUEST - NO TRUNCATION
        logger.info("\n" + "━"*80)
        logger.info("📤 TOGETHER AI API REQUEST (STREAMING)")
        logger.info("━"*80)
        logger.info(f"Model: {self.model}")
        logger.info(f"Temperature: {request_params['temperature']}")
        logger.info(f"Max Tokens: {request_params['max_tokens']}")
        logger.info(f"\nTotal Messages: {len(together_messages)}")
        logger.info("\n" + "-"*80)
        for i, msg in enumerate(together_messages, 1):
            logger.info(f"\nMessage {i} - Role: [{msg['role']}]")
            logger.info(f"Content Length: {len(msg['content'])} chars")
            logger.info(f"FULL Content:")
            logger.info(f"{msg['content']}")
            logger.info("-"*80)
        logger.info("━"*80 + "\n")

        # Stream response
        stream = await self.client.chat.completions.create(**request_params)

        full_content = ""
        chunk_count = 0
        final_usage = None
        final_model = self.model

        async for chunk in stream:
            if chunk.choices and len(chunk.choices) > 0:
                if chunk.choices[0].delta.content:
                    chunk_count += 1
                    content = chunk.choices[0].delta.content
                    full_content += content
                    yield content

            # Capture usage from final chunk (if available)
            if hasattr(chunk, 'usage') and chunk.usage:
                final_usage = {
                    "input_tokens": chunk.usage.prompt_tokens,
                    "output_tokens": chunk.usage.completion_tokens,
                    "total_tokens": chunk.usage.total_tokens,
                }
            if hasattr(chunk, 'model') and chunk.model:
                final_model = chunk.model

        # LOG FULL STREAMING RESPONSE
        logger.info("\n" + "━"*80)
        logger.info("📥 TOGETHER AI RESPONSE (STREAMING COMPLETE)")
        logger.info("━"*80)
        logger.info(f"Total Chunks: {chunk_count}")
        logger.info(f"Total Length: {len(full_content)} chars")
        logger.info(f"\nFULL Response Content:")
        logger.info(f"{full_content}")
        logger.info("━"*80 + "\n")

        # Track token usage if context provided
        if final_usage:
            tracking_context = kwargs.get("tracking_context", {})
            if tracking_context:
                await self._track_usage(
                    user_id=tracking_context.get("user_id"),
                    conversation_id=tracking_context.get("conversation_id"),
                    message_id=tracking_context.get("message_id"),
                    provider="together",
                    model=final_model,
                    usage=final_usage
                )

    def _convert_messages(self, messages: list[LLMMessage]) -> list[dict[str, str]]:
        """
        Convert LLMMessage objects to Together format.

        Args:
            messages: List of LLMMessage objects or dicts

        Returns:
            List of message dicts in Together format
        """
        converted = []
        for msg in messages:
            # Handle both LLMMessage objects and dicts
            if isinstance(msg, dict):
                converted.append({
                    "role": msg["role"],
                    "content": msg["content"],
                })
            else:
                converted.append({
                    "role": msg.role,
                    "content": msg.content,
                })
        return converted

    async def generate_with_tools(
        self,
        messages: list[LLMMessage],
        tools: list[dict],
        **kwargs: object
    ) -> LLMResponse:
        """
        Generate a response with tool/function calling support.

        Args:
            messages: List of conversation messages
            tools: List of tool/function schemas (OpenAI format)
            **kwargs: Additional generation parameters

        Returns:
            LLMResponse with content and optional tool_calls
        """
        # Convert messages to Together format
        together_messages = self._convert_messages(messages)

        # Prepare request parameters
        request_params = {
            "model": self.model,
            "messages": together_messages,
            "max_tokens": kwargs.get("max_tokens", self.max_tokens),
            "temperature": kwargs.get("temperature", self.temperature),
            "tools": tools,
            "tool_choice": "auto",  # Let model decide when to call tools
        }

        # LOG FULL API REQUEST - NO TRUNCATION
        logger.info("\n" + "━"*80)
        logger.info("📤 TOGETHER AI API REQUEST (WITH TOOLS)")
        logger.info("━"*80)
        logger.info(f"Model: {self.model}")
        logger.info(f"Temperature: {request_params['temperature']}")
        logger.info(f"Max Tokens: {request_params['max_tokens']}")
        logger.info(f"Tools: {[t['function']['name'] for t in tools]}")
        logger.info(f"\nTotal Messages: {len(together_messages)}")
        logger.info("\n" + "-"*80)
        for i, msg in enumerate(together_messages, 1):
            logger.info(f"\nMessage {i} - Role: [{msg['role']}]")
            logger.info(f"Content Length: {len(msg['content'])} chars")
            logger.info(f"FULL Content:")
            logger.info(f"{msg['content']}")
            logger.info("-"*80)
        logger.info("━"*80 + "\n")

        # Make API call
        response = await self.client.chat.completions.create(**request_params)

        # LOG FULL API RESPONSE
        full_content = response.choices[0].message.content or ""
        logger.info("\n" + "━"*80)
        logger.info("📥 TOGETHER AI RESPONSE (WITH TOOLS)")
        logger.info("━"*80)
        logger.info(f"Finish Reason: {response.choices[0].finish_reason}")
        logger.info(f"Tool Calls: {len(response.choices[0].message.tool_calls) if response.choices[0].message.tool_calls else 0}")
        if response.choices[0].message.tool_calls:
            for tc in response.choices[0].message.tool_calls:
                logger.info(f"  - {tc.function.name}({tc.function.arguments})")
        logger.info(f"Usage: {response.usage.total_tokens} tokens (in:{response.usage.prompt_tokens} out:{response.usage.completion_tokens})")
        logger.info(f"\nFULL Response Content ({len(full_content)} chars):")
        logger.info(f"{full_content}")
        logger.info("━"*80 + "\n")

        # Extract usage statistics
        usage: dict[str, int] = {
            "input_tokens": response.usage.prompt_tokens if response.usage else 0,
            "output_tokens": response.usage.completion_tokens if response.usage else 0,
            "total_tokens": response.usage.total_tokens if response.usage else 0,
        }

        # Extract tool calls if present
        tool_calls = None
        if response.choices[0].message.tool_calls:
            tool_calls = [
                {
                    "id": tc.id,
                    "type": tc.type,
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments
                    }
                }
                for tc in response.choices[0].message.tool_calls
            ]

        return LLMResponse(
            content=response.choices[0].message.content or "",
            model=response.model,
            usage=usage,
            cached=False,
            finish_reason=response.choices[0].finish_reason or "stop",
            tool_calls=tool_calls
        )

    @property
    def supports_caching(self) -> bool:
        """Together AI does not support prompt caching."""
        return False

    @property
    def supports_function_calling(self) -> bool:
        """Together AI supports function calling via OpenAI-compatible API."""
        return True

    @property
    def provider(self) -> str:
        """Provider is Together AI."""
        return "together"
