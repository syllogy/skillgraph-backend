"""
Azure OpenAI LLM client for enterprise GPT access.

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""

from collections.abc import AsyncIterator
from typing import Optional

from openai import AsyncAzureOpenAI, AzureOpenAI  # type: ignore[import-not-found]

from .base import BaseLLM, LLMMessage, LLMResponse


class AzureOpenAILLM(BaseLLM):
    """
    Azure OpenAI LLM implementation for enterprise deployments.

    Supports GPT models through Azure OpenAI Service with enterprise features
    like private endpoints, managed identity, and Azure AD authentication.
    """

    def __init__(
        self,
        model: str,  # Deployment name in Azure
        api_key: str,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        azure_endpoint: Optional[str] = None,
        api_version: str = "2024-02-15-preview",
        **kwargs: object
    ) -> None:
        """
        Initialize Azure OpenAI client.

        Args:
            model: Azure deployment name (e.g., gpt-4-deployment)
            api_key: Azure OpenAI API key
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            azure_endpoint: Azure OpenAI endpoint URL
            api_version: Azure API version
            **kwargs: Additional parameters
        """
        super().__init__(model, api_key, temperature, max_tokens, **kwargs)
        self.api_version = api_version

        # Get endpoint from kwargs or environment
        import os
        self.azure_endpoint = azure_endpoint or os.getenv("AZURE_OPENAI_ENDPOINT")

        if not self.azure_endpoint:
            raise ValueError("azure_endpoint must be provided or AZURE_OPENAI_ENDPOINT env var must be set")

        # Create Azure OpenAI client
        self.client: AsyncAzureOpenAI = AsyncAzureOpenAI(  # type: ignore[misc]
            api_key=api_key,
            api_version=api_version,
            azure_endpoint=self.azure_endpoint,
        )
        self._sync_client: Optional[AzureOpenAI] = None

    @property
    def sync_client(self) -> AzureOpenAI:
        """Lazy-load synchronous client."""
        if self._sync_client is None:
            self._sync_client = AzureOpenAI(
                api_key=self.api_key,
                api_version=self.api_version,
                azure_endpoint=self.azure_endpoint,
            )
        return self._sync_client

    async def generate(
        self,
        messages: list[LLMMessage],
        **kwargs: object
    ) -> LLMResponse:
        """
        Generate a response from Azure OpenAI.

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
            "model": self.model,  # This is the deployment name in Azure
            "messages": openai_messages,
            "max_tokens": kwargs.get("max_tokens", self.max_tokens) or self.max_tokens,
            "temperature": kwargs.get("temperature", self.temperature) or self.temperature,
        }

        # Make API call
        response = await self.client.chat.completions.create(**request_params)  # type: ignore[misc]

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
                provider="azure",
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
        Generate a streaming response from Azure OpenAI.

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
            "max_tokens": kwargs.get("max_tokens", self.max_tokens) or self.max_tokens,
            "temperature": kwargs.get("temperature", self.temperature) or self.temperature,
            "stream": True,
        }

        # Stream response
        stream = await self.client.chat.completions.create(**request_params)  # type: ignore[misc]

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
                    "input_tokens": chunk.usage.prompt_tokens,  # type: ignore[misc]
                    "output_tokens": chunk.usage.completion_tokens,  # type: ignore[misc]
                    "total_tokens": chunk.usage.total_tokens,  # type: ignore[misc]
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
                    provider="azure",
                    model=final_model,
                    usage=final_usage
                )

    def _convert_messages(self, messages: list[LLMMessage]) -> list[dict[str, str]]:
        """
        Convert LLMMessage objects to OpenAI format.

        Args:
            messages: List of LLMMessage objects

        Returns:
            List of message dicts in OpenAI format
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
        """Azure OpenAI does not support prompt caching."""
        return False

    @property
    def provider(self) -> str:
        """Provider is Azure OpenAI."""
        return "azure"

    @property
    def supports_function_calling(self) -> bool:
        """Azure OpenAI supports function/tool calling."""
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
        azure_messages = self._convert_messages(messages)

        logger.info(f"[AZURE TOOLS] Calling API with {len(tools)} tools")
        for tool in tools:
            logger.info(f"[AZURE TOOLS]   - {tool['function']['name']}: {tool['function'].get('description', '')}")

        # Prepare request parameters
        request_params = {
            "model": self.deployment_name,  # Azure uses deployment_name
            "messages": azure_messages,
            "max_tokens": kwargs.get("max_tokens", self.max_tokens),
            "temperature": kwargs.get("temperature", self.temperature),
            "tools": tools,
            "tool_choice": "auto",
        }

        # Make API call
        response = await self.client.chat.completions.create(**request_params)  # type: ignore[misc]

        logger.info(f"[AZURE TOOLS] Response received")
        logger.info(f"[AZURE TOOLS]   Finish reason: {response.choices[0].finish_reason}")  # type: ignore[misc]

        # Extract content and tool calls
        message = response.choices[0].message  # type: ignore[misc]
        content_text = message.content or ""  # type: ignore[misc]
        tool_calls = None

        if message.tool_calls:  # type: ignore[misc]
            logger.info(f"[AZURE TOOLS]   Tool calls: {len(message.tool_calls)}")  # type: ignore[misc]
            tool_calls = []
            for tc in message.tool_calls:  # type: ignore[misc]
                tool_call = {
                    "id": tc.id,  # type: ignore[misc]
                    "type": tc.type,  # type: ignore[misc]
                    "function": {
                        "name": tc.function.name,  # type: ignore[misc]
                        "arguments": tc.function.arguments  # type: ignore[misc]
                    }
                }
                tool_calls.append(tool_call)
                logger.info(f"[AZURE TOOLS]     - {tc.function.name}")  # type: ignore[misc]
                logger.info(f"[AZURE TOOLS]       Args: {tc.function.arguments}")  # type: ignore[misc]

        # Extract usage statistics
        usage: dict[str, int] = {
            "input_tokens": response.usage.prompt_tokens if response.usage else 0,  # type: ignore[misc]
            "output_tokens": response.usage.completion_tokens if response.usage else 0,  # type: ignore[misc]
            "total_tokens": response.usage.total_tokens if response.usage else 0,  # type: ignore[misc]
        }

        return LLMResponse(
            content=content_text,
            model=response.model,  # type: ignore[misc]
            finish_reason=response.choices[0].finish_reason or "stop",  # type: ignore[misc]
            tool_calls=tool_calls,
            usage=usage,
        )
