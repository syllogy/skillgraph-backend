"""
AWS Bedrock LLM client for enterprise Claude and Llama access.

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""

import json
import logging
from collections.abc import AsyncIterator
from typing import Optional

import boto3  # type: ignore[import-not-found]

from .base import BaseLLM, LLMMessage, LLMResponse

logger = logging.getLogger(__name__)


class BedrockLLM(BaseLLM):
    """
    AWS Bedrock LLM implementation for enterprise deployments.

    Supports Claude, Llama, and other models through AWS Bedrock.
    Provides enterprise features like VPC endpoints, IAM auth, and CloudWatch integration.
    """

    def __init__(
        self,
        model: str,
        api_key: str,  # AWS Access Key ID
        temperature: float = 0.7,
        max_tokens: int = 4096,
        aws_secret_key: Optional[str] = None,
        aws_region: str = "us-east-1",
        enable_caching: bool = True,
        db_session=None,
        **kwargs: object
    ) -> None:
        """
        Initialize Bedrock client.

        Args:
            model: Bedrock model ID (e.g., anthropic.claude-3-sonnet-20240229-v1:0)
            api_key: AWS Access Key ID
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            aws_secret_key: AWS Secret Access Key (defaults to env var)
            aws_region: AWS region
            enable_caching: Whether to enable prompt caching (Claude models only)
            db_session: Optional database session for token tracking
            **kwargs: Additional parameters
        """
        super().__init__(model, api_key, temperature, max_tokens, db_session, **kwargs)
        self.aws_region = aws_region
        self.enable_caching: bool = enable_caching

        # Create Bedrock Runtime client
        import os
        self.client = boto3.client(
            "bedrock-runtime",
            region_name=aws_region,
            aws_access_key_id=api_key,
            aws_secret_access_key=aws_secret_key or os.getenv("AWS_SECRET_ACCESS_KEY"),
        )

    async def generate(
        self,
        messages: list[LLMMessage],
        **kwargs: object
    ) -> LLMResponse:
        """
        Generate a response from Bedrock.

        Args:
            messages: List of conversation messages
            **kwargs: Additional generation parameters

        Returns:
            LLMResponse with generated content and metadata
        """
        # Convert messages to Bedrock format
        bedrock_messages = self._convert_messages(messages)

        # Prepare request body based on model type
        if "anthropic" in self.model.lower() or "claude" in self.model.lower():
            # Extract system messages and preserve cache_control
            system_content: Optional[list[dict] | str] = None
            system_messages_raw = []

            while bedrock_messages and bedrock_messages[0]["role"] == "system":
                system_msg = bedrock_messages.pop(0)
                system_messages_raw.append(system_msg)

            if system_messages_raw:
                # Check if ANY system message has cache_control in content
                has_cache_control = False

                for msg in system_messages_raw:
                    content = msg["content"]
                    if isinstance(content, list):
                        for item in content:
                            if isinstance(item, dict) and "cache_control" in item:
                                has_cache_control = True
                                logger.info(f"[BEDROCK-CACHE] Found cache_control!")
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
                    logger.info(f"[BEDROCK-CACHE] Using structured system content with cache_control")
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

            request_body = {
                "anthropic_version": "bedrock-2023-05-31",
                "messages": bedrock_messages,
                "max_tokens": kwargs.get("max_tokens", self.max_tokens) or self.max_tokens,
                "temperature": kwargs.get("temperature", self.temperature) or self.temperature,
            }

            # Add system message if present
            if system_content:
                request_body["system"] = system_content

            # LOG THE REQUEST
            logger.info("="*80)
            logger.info("[BEDROCK API] REQUEST TO BEDROCK (CLAUDE)")
            logger.info("="*80)
            logger.info(f"Model: {self.model}")
            logger.info(f"Max tokens: {request_body['max_tokens']}")
            logger.info(f"Temperature: {request_body['temperature']}")
            if system_content:
                logger.info(f"System content type: {type(system_content)}")
                logger.info(f"System content preview: {str(system_content)[:500]}...")
            logger.info(f"Messages: {len(bedrock_messages)} messages")
            logger.info("="*80)

        elif "meta" in self.model.lower():  # Llama models
            # Llama uses different format
            prompt = self._format_llama_prompt(messages)
            request_body = {
                "prompt": prompt,
                "max_gen_len": kwargs.get("max_tokens", self.max_tokens) or self.max_tokens,
                "temperature": kwargs.get("temperature", self.temperature) or self.temperature,
            }
        else:
            # Generic format
            request_body = {
                "messages": bedrock_messages,
                "max_tokens": kwargs.get("max_tokens", self.max_tokens) or self.max_tokens,
                "temperature": kwargs.get("temperature", self.temperature) or self.temperature,
            }

        # Make synchronous API call (Bedrock doesn't support async yet)
        response = self.client.invoke_model(
            modelId=self.model,
            body=json.dumps(request_body),
        )

        # Parse response
        response_body = json.loads(response["body"].read())

        # Extract content based on model type
        if "anthropic" in self.model.lower() or "claude" in self.model.lower():
            content = response_body.get("content", [{}])[0].get("text", "")
            usage_data = response_body.get("usage", {})
            usage = {
                "input_tokens": usage_data.get("input_tokens", 0),
                "output_tokens": usage_data.get("output_tokens", 0),
                "cache_creation_input_tokens": usage_data.get("cache_creation_input_tokens", 0),
                "cache_read_input_tokens": usage_data.get("cache_read_input_tokens", 0),
            }
            finish_reason = response_body.get("stop_reason", "stop")

            # LOG THE RESPONSE
            logger.info("="*80)
            logger.info("[BEDROCK API] RESPONSE FROM BEDROCK (CLAUDE)")
            logger.info("="*80)
            logger.info(f"Stop reason: {finish_reason}")
            logger.info(f"Usage: input={usage['input_tokens']}, output={usage['output_tokens']}")
            logger.info(f"Cache creation: {usage['cache_creation_input_tokens']}")
            logger.info(f"Cache read: {usage['cache_read_input_tokens']}")
            logger.info(f"Content length: {len(content)}")
            logger.info("="*80)
        elif "meta" in self.model.lower():
            content = response_body.get("generation", "")
            usage = {
                "input_tokens": response_body.get("prompt_token_count", 0),
                "output_tokens": response_body.get("generation_token_count", 0),
            }
            finish_reason = response_body.get("stop_reason", "stop")
        else:
            content = str(response_body.get("completion", ""))
            usage = {"input_tokens": 0, "output_tokens": 0}
            finish_reason = "stop"

        # Track token usage if context provided
        tracking_context = kwargs.get("tracking_context", {})
        if tracking_context:
            await self._track_usage(
                user_id=tracking_context.get("user_id"),
                conversation_id=tracking_context.get("conversation_id"),
                message_id=tracking_context.get("message_id"),
                provider="bedrock",
                model=self.model,
                usage=usage
            )

        return LLMResponse(
            content=content,
            model=self.model,
            usage=usage,
            cached=False,
            finish_reason=finish_reason,
        )

    async def generate_stream(
        self,
        messages: list[LLMMessage],
        **kwargs: object
    ) -> AsyncIterator[str]:
        """
        Generate a streaming response from Bedrock.

        Note: Bedrock streaming support varies by model.

        Args:
            messages: List of conversation messages
            **kwargs: Additional generation parameters

        Yields:
            Response text chunks as they become available
        """
        # Bedrock streaming is model-specific
        # For now, fall back to non-streaming and yield full response
        # Note: tracking happens in generate() method
        response = await self.generate(messages, **kwargs)
        yield response.content

    def _convert_messages(self, messages: list[LLMMessage]) -> list[dict[str, object]]:
        """
        Convert LLMMessage objects to Bedrock format.

        Preserves cache_control structure from dict messages (used by prompt builder).
        For LLMMessage objects, system messages are kept as system role (not user).

        Args:
            messages: List of LLMMessage objects or dicts

        Returns:
            List of message dicts in Bedrock format
        """
        bedrock_messages: list[dict[str, object]] = []

        for msg in messages:
            # Handle both LLMMessage objects and dicts
            if isinstance(msg, dict):
                # For dict messages, preserve the structure as-is
                # The prompt builder already formats messages correctly with cache_control inside content
                message_dict: dict[str, object] = {
                    "role": msg["role"],
                    "content": msg["content"],  # Keep content as-is (may be list with cache_control)
                }
            else:
                # LLMMessage object
                message_dict = {
                    "role": msg.role,  # Keep system as system (Bedrock supports it)
                    "content": msg.content,
                }
                # Add cache control if enabled and specified (for LLMMessage objects)
                if (
                    self.enable_caching
                    and msg.cache_control
                    and self.supports_caching
                ):
                    message_dict["cache_control"] = msg.cache_control

            bedrock_messages.append(message_dict)

        return bedrock_messages

    def _format_llama_prompt(self, messages: list[LLMMessage]) -> str:
        """
        Format messages as Llama prompt string.

        Args:
            messages: List of LLMMessage objects

        Returns:
            Formatted prompt string
        """
        prompt_parts = []
        for msg in messages:
            if msg.role == "system":
                prompt_parts.append(f"<<SYS>>\n{msg.content}\n<</SYS>>\n")
            elif msg.role == "user":
                prompt_parts.append(f"[INST] {msg.content} [/INST]")
            elif msg.role == "assistant":
                prompt_parts.append(msg.content)

        return "\n".join(prompt_parts)

    @property
    def supports_caching(self) -> bool:
        """
        Bedrock supports prompt caching for Claude models.

        Claude models on Bedrock support prompt caching via the system parameter
        with cache_control blocks, similar to direct Anthropic API.
        """
        return "claude" in self.model.lower()

    @property
    def provider(self) -> str:
        """Provider is AWS Bedrock."""
        return "bedrock"

    @property
    def supports_function_calling(self) -> bool:
        """
        Bedrock supports tool use for Claude models via converse API.
        Note: Only Claude models support tool use on Bedrock.
        """
        # Check if this is a Claude model
        return "claude" in self.model.lower()

    async def generate_with_tools(
        self,
        messages: list[LLMMessage],
        tools: list[dict],
        **kwargs: object
    ) -> LLMResponse:
        """
        Generate a response with tool/function calling support using Bedrock Converse API.

        Args:
            messages: List of conversation messages
            tools: List of tool/function schemas in OpenAI format
            **kwargs: Additional generation parameters

        Returns:
            LLMResponse with content and optional tool_calls
        """
        import logging
        import json as json_lib
        logger = logging.getLogger(__name__)

        if not self.supports_function_calling:
            logger.warning(f"[BEDROCK TOOLS] Model {self.model} does not support tool use. Falling back to regular generation.")
            return await self.generate(messages, **kwargs)

        # Convert OpenAI tool format to Bedrock tool format
        bedrock_tools = []
        for tool in tools:
            if "function" in tool:
                func = tool["function"]
                bedrock_tool = {
                    "toolSpec": {
                        "name": func["name"],
                        "description": func.get("description", ""),
                        "inputSchema": {
                            "json": func.get("parameters", {})
                        }
                    }
                }
                bedrock_tools.append(bedrock_tool)

        logger.info(f"[BEDROCK TOOLS] Calling API with {len(bedrock_tools)} tools")
        for tool in bedrock_tools:
            logger.info(f"[BEDROCK TOOLS]   - {tool['toolSpec']['name']}: {tool['toolSpec']['description']}")

        # Convert messages to Bedrock format
        # First convert using standard method to preserve cache_control
        converted_messages = self._convert_messages(messages)

        bedrock_messages = []
        system_content: list[dict] | None = None
        system_messages_raw = []

        # Extract system messages and preserve cache_control structure
        for msg in converted_messages:
            if msg["role"] == "system" or msg.get("role") == "user" and isinstance(messages[0], dict) and messages[0].get("role") == "system":
                # This is a system message
                system_messages_raw.append(msg)
            else:
                # Regular message
                content = msg["content"]
                bedrock_messages.append({
                    "role": msg["role"],
                    "content": [{"text": content}] if isinstance(content, str) else content
                })

        # Process system messages with cache_control support
        if system_messages_raw:
            # Check if ANY system message has cache_control in content
            has_cache_control = False
            for msg in system_messages_raw:
                content = msg.get("content")
                if isinstance(content, list):
                    for item in content:
                        if isinstance(item, dict) and "cache_control" in item:
                            has_cache_control = True
                            logger.info(f"[BEDROCK TOOLS] Found cache_control in system message!")
                            break
                if has_cache_control:
                    break

            if has_cache_control:
                # Use structured format preserving cache_control
                combined_content = []
                for msg in system_messages_raw:
                    content = msg.get("content")
                    if isinstance(content, list):
                        combined_content.extend(content)
                    elif isinstance(content, str):
                        combined_content.append({"type": "text", "text": content})
                system_content = combined_content
                logger.info(f"[BEDROCK TOOLS] Preserving cache_control in system message")
            else:
                # Simple text format
                system_content = []
                for msg in system_messages_raw:
                    content = msg.get("content")
                    if isinstance(content, str):
                        system_content.append({"text": content})
                    elif isinstance(content, list):
                        for item in content:
                            if isinstance(item, dict) and "text" in item:
                                system_content.append({"text": item["text"]})

        # Prepare request
        request = {
            "modelId": self.model,
            "messages": bedrock_messages,
            "toolConfig": {"tools": bedrock_tools},
            "inferenceConfig": {
                "maxTokens": kwargs.get("max_tokens", self.max_tokens),
                "temperature": kwargs.get("temperature", self.temperature),
            }
        }

        if system_content:
            request["system"] = system_content

        # LOG THE REQUEST
        logger.info("="*80)
        logger.info("[BEDROCK TOOLS] REQUEST WITH TOOLS")
        logger.info("="*80)
        logger.info(f"Model: {self.model}")
        logger.info(f"Tools: {len(bedrock_tools)}")
        if system_content:
            logger.info(f"System content blocks: {len(system_content)}")
            logger.info(f"System content preview: {str(system_content)[:500]}...")
        logger.info(f"Messages: {len(bedrock_messages)}")
        logger.info("="*80)

        # Call Bedrock Converse API
        response = self.client.converse(**request)

        logger.info(f"[BEDROCK TOOLS] Response received")
        logger.info(f"[BEDROCK TOOLS]   Stop reason: {response['stopReason']}")

        # Parse response
        content_text = ""
        tool_calls = None

        output = response.get("output", {})
        message_output = output.get("message", {})
        content_blocks = message_output.get("content", [])

        for block in content_blocks:
            if "text" in block:
                content_text += block["text"]
                logger.info(f"[BEDROCK TOOLS]   Text block: {block['text'][:100]}...")
            elif "toolUse" in block:
                if tool_calls is None:
                    tool_calls = []

                tool_use = block["toolUse"]
                # Convert Bedrock toolUse to OpenAI tool_call format
                tool_call = {
                    "id": tool_use.get("toolUseId", ""),
                    "type": "function",
                    "function": {
                        "name": tool_use.get("name", ""),
                        "arguments": tool_use.get("input", {})
                    }
                }
                tool_calls.append(tool_call)
                logger.info(f"[BEDROCK TOOLS]   Tool use: {tool_use.get('name')}")
                logger.info(f"[BEDROCK TOOLS]     Input: {tool_use.get('input')}")

        # Extract usage (Converse API returns different field names than invoke_model)
        usage_info = response.get("usage", {})
        usage = {
            "input_tokens": usage_info.get("inputTokens", 0),
            "output_tokens": usage_info.get("outputTokens", 0),
            "cache_creation_input_tokens": usage_info.get("cacheCreationInputTokens", 0),
            "cache_read_input_tokens": usage_info.get("cacheReadInputTokens", 0),
            "total_tokens": usage_info.get("totalTokens", 0),
        }

        # LOG THE RESPONSE
        logger.info("="*80)
        logger.info("[BEDROCK TOOLS] RESPONSE WITH TOOLS")
        logger.info("="*80)
        logger.info(f"Stop reason: {response.get('stopReason')}")
        logger.info(f"Usage: input={usage['input_tokens']}, output={usage['output_tokens']}")
        logger.info(f"Cache creation: {usage['cache_creation_input_tokens']}")
        logger.info(f"Cache read: {usage['cache_read_input_tokens']}")
        logger.info(f"Content blocks: {len(content_blocks)}")
        logger.info("="*80)

        # Track token usage if context provided
        tracking_context = kwargs.get("tracking_context", {})
        if tracking_context:
            await self._track_usage(
                user_id=tracking_context.get("user_id"),
                conversation_id=tracking_context.get("conversation_id"),
                message_id=tracking_context.get("message_id"),
                provider="bedrock",
                model=self.model,
                usage=usage
            )

        return LLMResponse(
            content=content_text,
            model=self.model,
            finish_reason=response.get("stopReason", "stop"),
            tool_calls=tool_calls,
            usage=usage,
        )
