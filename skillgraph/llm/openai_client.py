"""
OpenAI LLM client.

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""

from collections.abc import AsyncIterator

from openai import AsyncOpenAI, OpenAI  # type: ignore[import-not-found]

from .base import BaseLLM, LLMMessage, LLMResponse


class OpenAILLM(BaseLLM):
    """
    OpenAI LLM implementation.

    Supports GPT-4, GPT-3.5, and other OpenAI models.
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
        Initialize OpenAI client.

        Args:
            model: OpenAI model identifier (e.g., gpt-4, gpt-3.5-turbo)
            api_key: OpenAI API key
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            **kwargs: Additional parameters
        """
        super().__init__(model, api_key, temperature, max_tokens, **kwargs)
        self.client = AsyncOpenAI(api_key=api_key)
        self._sync_client: OpenAI | None = None

    @property
    def sync_client(self) -> OpenAI:
        """Lazy-load synchronous client."""
        if self._sync_client is None:
            self._sync_client = OpenAI(api_key=self.api_key)
        return self._sync_client

    async def generate(
        self,
        messages: list[LLMMessage],
        **kwargs: object
    ) -> LLMResponse:
        """
        Generate a response from OpenAI.

        Args:
            messages: List of conversation messages
            **kwargs: Additional generation parameters

        Returns:
            LLMResponse with generated content and metadata
        """
        # Convert messages to OpenAI format
        openai_messages = self._convert_messages(messages)

        # Prepare request parameters
        request_params = {
            "model": self.model,
            "messages": openai_messages,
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
                provider="openai",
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
        Generate a streaming response from OpenAI.

        Args:
            messages: List of conversation messages
            **kwargs: Additional generation parameters

        Yields:
            Response text chunks as they become available
        """
        # Convert messages to OpenAI format
        openai_messages = self._convert_messages(messages)

        # Prepare request parameters
        request_params = {
            "model": self.model,
            "messages": openai_messages,
            "max_tokens": kwargs.get("max_tokens", self.max_tokens),
            "temperature": kwargs.get("temperature", self.temperature),
            "stream": True,
        }

        # Stream response
        stream = await self.client.chat.completions.create(**request_params)

        # Track usage from final chunk
        final_usage = None
        final_model = self.model

        async for chunk in stream:
            if chunk.choices and len(chunk.choices) > 0:
                if chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content

            # Capture usage from final chunk (if available)
            if hasattr(chunk, 'usage') and chunk.usage:
                final_usage = {
                    "input_tokens": chunk.usage.prompt_tokens,
                    "output_tokens": chunk.usage.completion_tokens,
                    "total_tokens": chunk.usage.total_tokens,
                }
            if hasattr(chunk, 'model') and chunk.model:
                final_model = chunk.model

        # Track token usage if context provided
        if final_usage:
            tracking_context = kwargs.get("tracking_context", {})
            if tracking_context:
                await self._track_usage(
                    user_id=tracking_context.get("user_id"),
                    conversation_id=tracking_context.get("conversation_id"),
                    message_id=tracking_context.get("message_id"),
                    provider="openai",
                    model=final_model,
                    usage=final_usage
                )

    def _convert_messages(self, messages: list[LLMMessage]) -> list[dict[str, str]]:
        """
        Convert LLMMessage objects to OpenAI format.

        Args:
            messages: List of LLMMessage objects or dicts

        Returns:
            List of message dicts in OpenAI format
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

    @property
    def supports_caching(self) -> bool:
        """OpenAI does not support prompt caching."""
        return False

    @property
    def provider(self) -> str:
        """Provider is OpenAI."""
        return "openai"

    @property
    def supports_function_calling(self) -> bool:
        """OpenAI supports function/tool calling."""
        return True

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
            tools: List of tool/function schemas in OpenAI format
            **kwargs: Additional generation parameters

        Returns:
            LLMResponse with content and optional tool_calls
        """
        import logging
        logger = logging.getLogger(__name__)

        # Convert messages to OpenAI format
        openai_messages = self._convert_messages(messages)

        logger.info(f"[OPENAI TOOLS] Calling API with {len(tools)} tools")
        for tool in tools:
            logger.info(f"[OPENAI TOOLS]   - {tool['function']['name']}: {tool['function'].get('description', '')}")

        # Prepare request parameters
        request_params = {
            "model": self.model,
            "messages": openai_messages,
            "max_tokens": kwargs.get("max_tokens", self.max_tokens),
            "temperature": kwargs.get("temperature", self.temperature),
            "tools": tools,
            "tool_choice": "auto",
        }

        # Make API call
        response = await self.client.chat.completions.create(**request_params)

        logger.info(f"[OPENAI TOOLS] Response received")
        logger.info(f"[OPENAI TOOLS]   Finish reason: {response.choices[0].finish_reason}")

        # Extract content and tool calls
        message = response.choices[0].message
        content_text = message.content or ""
        tool_calls = None

        if message.tool_calls:
            logger.info(f"[OPENAI TOOLS]   Tool calls: {len(message.tool_calls)}")
            tool_calls = []
            for tc in message.tool_calls:
                tool_call = {
                    "id": tc.id,
                    "type": tc.type,
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments
                    }
                }
                tool_calls.append(tool_call)
                logger.info(f"[OPENAI TOOLS]     - {tc.function.name}")
                logger.info(f"[OPENAI TOOLS]       Args: {tc.function.arguments}")

        # Extract usage statistics
        usage: dict[str, int] = {
            "input_tokens": response.usage.prompt_tokens if response.usage else 0,
            "output_tokens": response.usage.completion_tokens if response.usage else 0,
            "total_tokens": response.usage.total_tokens if response.usage else 0,
        }

        return LLMResponse(
            content=content_text,
            model=response.model,
            finish_reason=response.choices[0].finish_reason or "stop",
            tool_calls=tool_calls,
            usage=usage,
        )
