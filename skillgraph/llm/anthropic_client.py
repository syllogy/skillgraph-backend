"""
Anthropic/Claude LLM client with prompt caching support.

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""

import logging
from collections.abc import AsyncIterator
from typing import Any, Optional, cast
import uuid

from anthropic import Anthropic, AsyncAnthropic  # type: ignore[import-not-found]

from .base import BaseLLM, LLMMessage, LLMResponse

logger = logging.getLogger(__name__)


class AnthropicLLM(BaseLLM):
    """
    Anthropic/Claude LLM implementation with prompt caching support.

    Supports Claude models including Sonnet 4, Opus, and Haiku.
    Implements prompt caching for 90% cost reduction on repeated context.
    """

    def __init__(
        self,
        model: str,
        api_key: str,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        enable_caching: bool = True,
        db_session=None,
        **kwargs: object
    ) -> None:
        """
        Initialize Anthropic client.

        Args:
            model: Claude model identifier (e.g., claude-sonnet-4-20250514)
            api_key: Anthropic API key
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            enable_caching: Whether to enable prompt caching
            db_session: Optional database session for token tracking
            **kwargs: Additional parameters
        """
        super().__init__(model, api_key, temperature, max_tokens, db_session, **kwargs)
        self.enable_caching: bool = enable_caching
        self.client: AsyncAnthropic = AsyncAnthropic(api_key=api_key)
        self._sync_client: Optional[Anthropic] = None

    @property
    def sync_client(self) -> Anthropic:
        """Lazy-load synchronous client."""
        if self._sync_client is None:
            self._sync_client = Anthropic(api_key=self.api_key)
        return self._sync_client

    async def generate(
        self,
        messages: list[LLMMessage],
        **kwargs: object
    ) -> LLMResponse:
        """
        Generate a response from Claude.

        Args:
            messages: List of conversation messages
            **kwargs: Additional generation parameters

        Returns:
            LLMResponse with generated content and metadata
        """
        # Convert messages to Anthropic format
        anthropic_messages = self._convert_messages(messages)

        # Extract ALL system messages - preserve cache_control if present!
        system_content: Optional[list[dict] | str] = None
        system_messages_raw = []

        while anthropic_messages and anthropic_messages[0]["role"] == "system":
            system_msg = anthropic_messages.pop(0)
            system_messages_raw.append(system_msg)

        if system_messages_raw:
            # Check if ANY system message has cache_control in content
            has_cache_control = False
            import logging
            logger = logging.getLogger(__name__)

            for msg in system_messages_raw:
                content = msg["content"]
                if isinstance(content, list):
                    for item in content:
                        if isinstance(item, dict) and "cache_control" in item:
                            has_cache_control = True
                            logger.info(f"[GENERATE-CACHE]   ✓ Found cache_control!")
                            break
                if has_cache_control:
                    break

            if has_cache_control:
                # Combine all system messages into a single list, preserving structure
                combined_content = []
                for msg in system_messages_raw:
                    content = msg["content"]
                    if isinstance(content, list):
                        combined_content.extend(content)
                    elif isinstance(content, str):
                        combined_content.append({"type": "text", "text": content})
                system_content = combined_content
                logger.info(f"[GENERATE-CACHE] Using structured system content with cache_control")
            else:
                # No cache_control - use simple string format
                system_parts = []
                for msg in system_messages_raw:
                    content = msg["content"]
                    if isinstance(content, str):
                        system_parts.append(content)
                    elif isinstance(content, list):
                        for item in content:
                            if isinstance(item, dict) and "text" in item:
                                system_parts.append(item["text"])
                system_content = "\n\n".join(system_parts) if system_parts else None

        system_message = system_content

        # Extract parameters with proper types
        max_tokens = cast(int, kwargs.get("max_tokens", self.max_tokens))
        temperature = cast(float, kwargs.get("temperature", self.temperature))

        # LOG THE REQUEST
        import logging
        import json as json_lib
        logger = logging.getLogger(__name__)
        logger.info("="*80)
        logger.info("[ANTHROPIC API] REQUEST TO ANTHROPIC")
        logger.info("="*80)
        logger.info(f"Model: {self.model}")
        logger.info(f"Max tokens: {max_tokens}")
        logger.info(f"Temperature: {temperature}")
        logger.info(f"System message: {system_message[:500] if system_message else None}...")
        logger.info(f"Messages: {json_lib.dumps(anthropic_messages, indent=2, default=str)[:1000]}...")
        logger.info("="*80)

        # Make API call with explicit parameters
        # Type ignore needed because anthropic_messages is list[dict[str, object]]
        # but SDK expects Iterable[MessageParam]
        if system_message:
            response = await self.client.messages.create(  # type: ignore[arg-type]
                model=self.model,
                messages=anthropic_messages,
                max_tokens=max_tokens,
                temperature=temperature,
                system=system_message,
            )
        else:
            response = await self.client.messages.create(  # type: ignore[arg-type]
                model=self.model,
                messages=anthropic_messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )

        # LOG THE RESPONSE
        logger.info("="*80)
        logger.info("[ANTHROPIC API] RESPONSE FROM ANTHROPIC")
        logger.info("="*80)
        logger.info(f"Model: {response.model}")
        logger.info(f"Stop reason: {response.stop_reason}")
        logger.info(f"Usage: input={response.usage.input_tokens}, output={response.usage.output_tokens}")
        logger.info(f"Cache creation: {getattr(response.usage, 'cache_creation_input_tokens', 0)}")
        logger.info(f"Cache read: {getattr(response.usage, 'cache_read_input_tokens', 0)}")
        logger.info(f"Content length: {len(str(response.content))}")
        logger.info("="*80)

        # Extract usage statistics
        usage: dict[str, int] = {
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
            "cache_creation_input_tokens": getattr(
                response.usage, "cache_creation_input_tokens", 0
            ),
            "cache_read_input_tokens": getattr(
                response.usage, "cache_read_input_tokens", 0
            ),
        }

        cached = usage.get("cache_read_input_tokens", 0) > 0

        # Extract text content from response
        content_text: str = ""
        if response.content:
            first_block = response.content[0]
            content_text = str(getattr(first_block, "text", ""))

        # Track token usage if context provided
        tracking_context = kwargs.get("tracking_context", {})
        if tracking_context:
            await self._track_usage(
                user_id=tracking_context.get("user_id"),
                conversation_id=tracking_context.get("conversation_id"),
                message_id=tracking_context.get("message_id"),
                provider="anthropic",
                model=response.model,
                usage=usage
            )

        return LLMResponse(
            content=content_text,
            model=response.model,
            usage=usage,
            cached=cached,
            finish_reason=response.stop_reason or "stop",
        )

    async def generate_stream(
        self,
        messages: list[LLMMessage],
        **kwargs: object
    ) -> AsyncIterator[str]:
        """
        Generate a streaming response from Claude.

        Args:
            messages: List of conversation messages
            **kwargs: Additional generation parameters

        Yields:
            Response text chunks as they become available
        """
        # Convert messages to Anthropic format
        anthropic_messages = self._convert_messages(messages)

        # Extract ALL system messages - preserve cache_control if present!
        system_content: Optional[list[dict] | str] = None
        system_messages_raw = []

        while anthropic_messages and anthropic_messages[0]["role"] == "system":
            system_msg = anthropic_messages.pop(0)
            system_messages_raw.append(system_msg)

        if system_messages_raw:
            # Check if ANY system message has cache_control in content
            has_cache_control = False
            import logging
            logger = logging.getLogger(__name__)

            for msg in system_messages_raw:
                content = msg["content"]
                logger.info(f"[CACHE_CHECK] System message content type: {type(content)}")
                if isinstance(content, list):
                    logger.info(f"[CACHE_CHECK] Content is list with {len(content)} items")
                    for i, item in enumerate(content):
                        logger.info(f"[CACHE_CHECK]   Item {i}: {item.keys() if isinstance(item, dict) else type(item)}")
                        if isinstance(item, dict) and "cache_control" in item:
                            has_cache_control = True
                            logger.info(f"[CACHE_CHECK]   ✓ Found cache_control in item {i}!")
                            break
                else:
                    logger.info(f"[CACHE_CHECK] Content is string (no cache_control)")

            logger.info(f"[CACHE_CHECK] Final decision: has_cache_control={has_cache_control}")

            if has_cache_control:
                # Combine all system messages into a single list
                # IMPORTANT: When extending, cache_control must remain on the FIRST block
                # and all subsequent blocks should NOT have cache_control
                #
                # Per Anthropic docs: cache_control on a block creates a cache breakpoint
                # Only content up to and including that block is cached
                combined_content = []

                for msg in system_messages_raw:
                    content = msg["content"]
                    if isinstance(content, list):
                        # Add all items from this message's content
                        combined_content.extend(content)
                    elif isinstance(content, str):
                        # Convert string to text block (no cache_control on dynamic content)
                        combined_content.append({"type": "text", "text": content})

                system_content = combined_content
            else:
                # No cache_control - use simple string format
                system_parts = []
                for msg in system_messages_raw:
                    content = msg["content"]
                    if isinstance(content, str):
                        system_parts.append(content)
                    elif isinstance(content, list):
                        for item in content:
                            if isinstance(item, dict) and "text" in item:
                                system_parts.append(item["text"])
                system_content = "\n\n".join(system_parts) if system_parts else None

        # Extract parameters with proper types
        max_tokens = cast(int, kwargs.get("max_tokens", self.max_tokens))
        temperature = cast(float, kwargs.get("temperature", self.temperature))

        # LOG THE ACTUAL API REQUEST
        import logging
        import json as json_lib
        logger = logging.getLogger(__name__)
        logger.info("="*80)
        logger.info("[ANTHROPIC API] FINAL STREAMING REQUEST")
        logger.info("="*80)
        logger.info(f"Model: {self.model}")
        logger.info(f"System content type: {type(system_content)}")
        if system_content:
            # Log full system content for debugging cache issues
            system_json = json_lib.dumps(system_content, indent=2, default=str)
            logger.info(f"System content (first 3000 chars): {system_json[:3000]}")

            # Log cache_control positions
            if isinstance(system_content, list):
                for i, block in enumerate(system_content):
                    if isinstance(block, dict):
                        has_cache = "cache_control" in block
                        text_preview = block.get("text", "")[:100] if "text" in block else "N/A"
                        logger.info(f"  Block {i}: has_cache_control={has_cache}, text_preview='{text_preview}...'")

        logger.info(f"Number of user/assistant messages: {len(anthropic_messages)}")
        logger.info("="*80)

        # Stream response with explicit parameters
        # Type ignore needed because anthropic_messages is list[dict[str, object]]
        # but SDK expects Iterable[MessageParam]
        if system_content:
            async with self.client.messages.stream(  # type: ignore[arg-type]
                model=self.model,
                messages=anthropic_messages,
                max_tokens=max_tokens,
                temperature=temperature,
                system=system_content,
            ) as stream:
                async for text in stream.text_stream:
                    yield text

                # Get final message with usage stats
                final_message = await stream.get_final_message()
                logger.info("="*80)
                logger.info("[ANTHROPIC API] STREAMING RESPONSE COMPLETE")
                logger.info("="*80)
                logger.info(f"Input tokens: {final_message.usage.input_tokens}")
                logger.info(f"Output tokens: {final_message.usage.output_tokens}")
                logger.info(f"Cache creation tokens: {getattr(final_message.usage, 'cache_creation_input_tokens', 0)}")
                logger.info(f"Cache read tokens: {getattr(final_message.usage, 'cache_read_input_tokens', 0)}")
                logger.info("="*80)

                # Track token usage if context provided
                tracking_context = kwargs.get("tracking_context", {})
                if tracking_context:
                    usage = {
                        "input_tokens": final_message.usage.input_tokens,
                        "output_tokens": final_message.usage.output_tokens,
                        "cache_creation_input_tokens": getattr(final_message.usage, 'cache_creation_input_tokens', 0),
                        "cache_read_input_tokens": getattr(final_message.usage, 'cache_read_input_tokens', 0)
                    }
                    await self._track_usage(
                        user_id=tracking_context.get("user_id"),
                        conversation_id=tracking_context.get("conversation_id"),
                        message_id=tracking_context.get("message_id"),
                        provider="anthropic",
                        model=final_message.model,
                        usage=usage
                    )
        else:
            async with self.client.messages.stream(  # type: ignore[arg-type]
                model=self.model,
                messages=anthropic_messages,
                max_tokens=max_tokens,
                temperature=temperature,
            ) as stream:
                async for text in stream.text_stream:
                    yield text

                # Get final message with usage stats
                final_message = await stream.get_final_message()
                logger.info("="*80)
                logger.info("[ANTHROPIC API] STREAMING RESPONSE COMPLETE")
                logger.info("="*80)
                logger.info(f"Input tokens: {final_message.usage.input_tokens}")
                logger.info(f"Output tokens: {final_message.usage.output_tokens}")
                logger.info(f"Cache creation tokens: {getattr(final_message.usage, 'cache_creation_input_tokens', 0)}")
                logger.info(f"Cache read tokens: {getattr(final_message.usage, 'cache_read_input_tokens', 0)}")
                logger.info("="*80)

                # Track token usage if context provided
                tracking_context = kwargs.get("tracking_context", {})
                if tracking_context:
                    usage = {
                        "input_tokens": final_message.usage.input_tokens,
                        "output_tokens": final_message.usage.output_tokens,
                        "cache_creation_input_tokens": getattr(final_message.usage, 'cache_creation_input_tokens', 0),
                        "cache_read_input_tokens": getattr(final_message.usage, 'cache_read_input_tokens', 0)
                    }
                    await self._track_usage(
                        user_id=tracking_context.get("user_id"),
                        conversation_id=tracking_context.get("conversation_id"),
                        message_id=tracking_context.get("message_id"),
                        provider="anthropic",
                        model=final_message.model,
                        usage=usage
                    )

    def _convert_messages(self, messages: list[LLMMessage]) -> list[dict[str, object]]:
        """
        Convert LLMMessage objects to Anthropic format.

        Args:
            messages: List of LLMMessage objects or dicts

        Returns:
            List of message dicts in Anthropic format
        """
        import logging
        logger = logging.getLogger(__name__)

        anthropic_messages: list[dict[str, object]] = []

        for i, msg in enumerate(messages):
            logger.info(f"[CONVERT] Message {i}: type={type(msg)}, role={msg.get('role') if isinstance(msg, dict) else msg.role}")
            if isinstance(msg, dict):
                logger.info(f"[CONVERT]   Dict message, content type: {type(msg.get('content'))}")
                if isinstance(msg.get('content'), list):
                    logger.info(f"[CONVERT]   Content is list with {len(msg['content'])} items")
                    for j, item in enumerate(msg['content']):
                        if isinstance(item, dict):
                            logger.info(f"[CONVERT]     Item {j} keys: {item.keys()}")

            # Handle both LLMMessage objects and dicts
            if isinstance(msg, dict):
                # For dict messages, preserve the structure as-is
                # The prompt builder already formats messages correctly with cache_control inside content
                message_dict: dict[str, object] = {
                    "role": msg["role"],
                    "content": msg["content"],  # Keep content as-is (may be list with cache_control)
                }
                # Note: cache_control may be inside content blocks, not at message level
            else:
                message_dict = {
                    "role": msg.role,
                    "content": msg.content,
                }
                # Add cache control if enabled and specified (for LLMMessage objects)
                if (
                    self.enable_caching
                    and msg.cache_control
                    and self.supports_caching
                ):
                    message_dict["cache_control"] = msg.cache_control

            anthropic_messages.append(message_dict)

        return anthropic_messages

    @property
    def supports_caching(self) -> bool:
        """Anthropic supports prompt caching."""
        return True

    @property
    def provider(self) -> str:
        """Provider is Anthropic."""
        return "anthropic"

    @property
    def supports_function_calling(self) -> bool:
        """Anthropic supports function/tool calling."""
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

        # Convert messages to Anthropic format
        anthropic_messages = self._convert_messages(messages)

        # Extract system messages (preserve cache_control structure)
        system_content: list[dict] | str | None = None
        system_parts: list[dict | str] = []

        while anthropic_messages and anthropic_messages[0]["role"] == "system":
            system_msg = anthropic_messages.pop(0)
            content = system_msg["content"]
            if isinstance(content, str):
                system_parts.append(content)
            elif isinstance(content, list):
                # Preserve list structure with cache_control
                for item in content:
                    if isinstance(item, dict):
                        system_parts.append(item)  # Keep full dict with cache_control
                    else:
                        system_parts.append(str(item))

        # Combine system parts - preserve structure if any have cache_control
        if system_parts:
            has_cache_control = any(
                isinstance(part, dict) and "cache_control" in part
                for part in system_parts
            )
            if has_cache_control:
                # Keep as list to preserve cache_control
                system_content = [part if isinstance(part, dict) else {"type": "text", "text": part} for part in system_parts]
                logger.info(f"[ANTHROPIC TOOLS] Preserving cache_control in system message")
            else:
                # Just strings - join them
                system_content = "\n\n".join(str(part.get("text", part)) if isinstance(part, dict) else str(part) for part in system_parts)
        else:
            system_content = None

        # Convert OpenAI tool format to Anthropic tool format
        anthropic_tools = []
        for tool in tools:
            if "function" in tool:
                func = tool["function"]
                anthropic_tool = {
                    "name": func["name"],
                    "description": func.get("description", ""),
                    "input_schema": func.get("parameters", {})
                }
                anthropic_tools.append(anthropic_tool)

        logger.info(f"[ANTHROPIC TOOLS] Converted {len(tools)} tools to Anthropic format")
        for tool in anthropic_tools:
            logger.info(f"[ANTHROPIC TOOLS]   - {tool['name']}: {tool['description']}")

        # Extract parameters
        max_tokens = cast(int, kwargs.get("max_tokens", self.max_tokens))
        temperature = cast(float, kwargs.get("temperature", self.temperature))

        # Call Anthropic API with tools
        logger.info(f"[ANTHROPIC TOOLS] Calling API with {len(anthropic_tools)} tools")

        response = await self.client.messages.create(
            model=self.model,
            messages=anthropic_messages,  # type: ignore[arg-type]
            max_tokens=max_tokens,
            temperature=temperature,
            system=system_content if system_content else None,  # type: ignore[arg-type]
            tools=anthropic_tools if anthropic_tools else None,
        )

        logger.info(f"[ANTHROPIC TOOLS] Response received")
        logger.info(f"[ANTHROPIC TOOLS]   Stop reason: {response.stop_reason}")
        logger.info(f"[ANTHROPIC TOOLS]   Content blocks: {len(response.content)}")

        # Parse response
        content_text = ""
        tool_calls = []

        for block in response.content:
            if block.type == "text":
                content_text += block.text
                logger.info(f"[ANTHROPIC TOOLS]   Text block: {block.text[:100]}...")
            elif block.type == "tool_use":
                # Convert Anthropic tool_use to OpenAI tool_call format
                tool_call = {
                    "id": block.id,
                    "type": "function",
                    "function": {
                        "name": block.name,
                        "arguments": block.input
                    }
                }
                tool_calls.append(tool_call)
                logger.info(f"[ANTHROPIC TOOLS]   Tool use: {block.name}")
                logger.info(f"[ANTHROPIC TOOLS]     Input: {block.input}")

        # Build usage dict
        usage = {
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
            "cache_creation_input_tokens": getattr(response.usage, 'cache_creation_input_tokens', 0),
            "cache_read_input_tokens": getattr(response.usage, 'cache_read_input_tokens', 0)
        }

        # Track token usage if context provided
        tracking_context = kwargs.get("tracking_context", {})
        if tracking_context:
            await self._track_usage(
                user_id=tracking_context.get("user_id"),
                conversation_id=tracking_context.get("conversation_id"),
                message_id=tracking_context.get("message_id"),
                provider="anthropic",
                model=self.model,
                usage=usage
            )

        return LLMResponse(
            content=content_text,
            model=self.model,
            finish_reason=response.stop_reason or "stop",
            tool_calls=tool_calls if tool_calls else None,
            usage=usage
        )
