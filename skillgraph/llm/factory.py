"""
LLM Factory for creating LLM instances from configuration.

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""

import os
from typing import Optional

from ..config.models import AgentConfig, ModelConfig
from .anthropic_client import AnthropicLLM
from .azure_client import AzureOpenAILLM
from .base import BaseLLM
from .bedrock_client import BedrockLLM
from .deepseek_client import DeepSeekLLM
from .huggingface_client import HuggingFaceLLM
from .openai_client import OpenAILLM
from .together_client import TogetherLLM


class LLMFactory:
    """
    Factory for creating LLM instances from configuration.

    Supports multiple providers: Anthropic, OpenAI, Together AI.
    """

    def __init__(self, config: AgentConfig, db_session=None) -> None:
        """
        Initialize LLM factory.

        Args:
            config: Agent configuration containing model settings
            db_session: Optional database session for token tracking
        """
        self.config = config
        self.db_session = db_session
        self._llm_cache: dict[str, BaseLLM] = {}

    def create_llm(self, model_alias: str) -> BaseLLM:
        """
        Create an LLM instance for the given model alias.

        Args:
            model_alias: Model alias from configuration (alpha, beta, gamma, utility)

        Returns:
            BaseLLM instance configured for the specified model

        Raises:
            ValueError: If model alias is not found or provider is not supported
        """
        # Check cache
        if model_alias in self._llm_cache:
            return self._llm_cache[model_alias]

        # Get model config
        if model_alias not in self.config.models:
            raise ValueError(f"Model alias '{model_alias}' not found in configuration")

        model_config = self.config.models[model_alias]

        # Create LLM instance
        llm = self._create_llm_instance(model_alias, model_config)

        # Cache and return
        self._llm_cache[model_alias] = llm
        return llm

    def _create_llm_instance(
        self,
        alias: str,
        config: ModelConfig
    ) -> BaseLLM:
        """
        Create an LLM instance from model configuration.

        Args:
            alias: Model alias
            config: Model configuration

        Returns:
            BaseLLM instance

        Raises:
            ValueError: If provider is not supported
        """
        # Get API key from environment
        api_key = self._get_api_key(config.provider)

        # Create instance based on provider
        if config.provider == "anthropic":
            return AnthropicLLM(
                model=config.model,
                api_key=api_key,
                temperature=config.temperature,
                max_tokens=config.max_tokens,
                enable_caching=config.supports_caching,
                db_session=self.db_session,
            )

        elif config.provider == "openai":
            return OpenAILLM(
                model=config.model,
                api_key=api_key,
                temperature=config.temperature,
                max_tokens=config.max_tokens,
                db_session=self.db_session,
            )

        elif config.provider == "together":
            return TogetherLLM(
                model=config.model,
                api_key=api_key,
                temperature=config.temperature,
                max_tokens=config.max_tokens,
                db_session=self.db_session,
            )

        elif config.provider == "deepseek":
            return DeepSeekLLM(
                model=config.model,
                api_key=api_key,
                temperature=config.temperature,
                max_tokens=config.max_tokens,
                db_session=self.db_session,
            )

        elif config.provider == "bedrock":
            return BedrockLLM(
                model=config.model,
                api_key=api_key,  # AWS Access Key ID
                temperature=config.temperature,
                max_tokens=config.max_tokens,
                aws_region=os.getenv("AWS_REGION", "us-east-1"),
                db_session=self.db_session,
            )

        elif config.provider == "azure":
            return AzureOpenAILLM(
                model=config.model,
                api_key=api_key,
                temperature=config.temperature,
                max_tokens=config.max_tokens,
                azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
                db_session=self.db_session,
            )

        elif config.provider == "huggingface":
            return HuggingFaceLLM(
                model=config.model,
                api_key=api_key,
                temperature=config.temperature,
                max_tokens=config.max_tokens,
                db_session=self.db_session,
            )

        else:
            raise ValueError(f"Unsupported provider: {config.provider}")

    def _get_api_key(self, provider: str) -> str:
        """
        Get API key for the given provider from environment.

        Args:
            provider: Provider name (anthropic, openai, together)

        Returns:
            API key string

        Raises:
            ValueError: If API key is not set
        """
        key_map = {
            "anthropic": "API_KEY_ANTHROPIC",
            "openai": "API_KEY_OPENAI",
            "together": "API_KEY_TOGETHER",
            "deepseek": "API_KEY_DEEPSEEK",
            "bedrock": "AWS_ACCESS_KEY_ID",
            "azure": "AZURE_OPENAI_API_KEY",
            "huggingface": "API_KEY_HUGGINGFACE",
        }

        env_var = key_map.get(provider)
        if not env_var:
            raise ValueError(f"Unknown provider: {provider}")

        api_key = os.getenv(env_var)
        if not api_key:
            raise ValueError(
                f"API key for {provider} not found. "
                f"Set {env_var} environment variable."
            )

        return api_key

    def get_cached_llm(self, model_alias: str) -> Optional[BaseLLM]:
        """
        Get a cached LLM instance if available.

        Args:
            model_alias: Model alias

        Returns:
            BaseLLM instance if cached, None otherwise
        """
        return self._llm_cache.get(model_alias)

    def clear_cache(self) -> None:
        """Clear all cached LLM instances."""
        self._llm_cache.clear()
