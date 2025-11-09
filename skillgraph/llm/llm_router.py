"""
LLM Router - Complexity-based routing to alpha/beta/gamma/utility models

Routes queries to appropriate LLM based on complexity classification:
- Simple queries → Gamma (cheapest, fastest)
- Moderate queries → Beta (balanced)
- Complex queries → Alpha (most capable)

Includes fallback logic and routing analytics.

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""
from typing import Optional, Dict, Any, List
from enum import Enum

from .base import BaseLLM
from .factory import LLMFactory


class ComplexityLevel(str, Enum):
    """Query complexity levels."""
    SIMPLE = "simple"
    MODERATE = "moderate"
    COMPLEX = "complex"


class ModelTier(str, Enum):
    """Model capability tiers."""
    ALPHA = "alpha"  # Most capable (e.g., Claude Opus, GPT-4)
    BETA = "beta"  # Balanced (e.g., Claude Sonnet, GPT-4 Turbo)
    GAMMA = "gamma"  # Fast & cheap (e.g., Claude Haiku, GPT-3.5 Turbo)
    UTILITY = "utility"  # Lightweight (e.g., Qwen 0.6B)


class LLMRouter:
    """
    Routes queries to appropriate LLM based on complexity.

    Routing Strategy:
    - Simple queries → Gamma (factual, greetings, basic info)
    - Moderate queries → Beta (analysis, comparisons, multi-step)
    - Complex queries → Alpha (strategic, creative, deep analysis)

    Fallback Logic:
    - If Alpha fails → try Beta
    - If Beta fails → try Gamma
    - If Gamma fails → error

    Features:
    - Complexity classification via Utility LLM
    - Automatic fallback on errors
    - Routing decision tracking
    - Cost/latency analytics
    """

    def __init__(
        self,
        alpha_llm: BaseLLM,
        beta_llm: BaseLLM,
        gamma_llm: BaseLLM,
        utility_llm: BaseLLM,
    ):
        """
        Initialize LLM Router.

        Args:
            alpha_llm: Most capable model (Opus, GPT-4)
            beta_llm: Balanced model (Sonnet, GPT-4 Turbo)
            gamma_llm: Fast model (Haiku, GPT-3.5)
            utility_llm: Lightweight model (Qwen 0.6B)
        """
        self.models = {
            ModelTier.ALPHA: alpha_llm,
            ModelTier.BETA: beta_llm,
            ModelTier.GAMMA: gamma_llm,
            ModelTier.UTILITY: utility_llm,
        }

        # Routing stats
        self._routing_decisions = {
            ModelTier.ALPHA: 0,
            ModelTier.BETA: 0,
            ModelTier.GAMMA: 0,
            ModelTier.UTILITY: 0,
        }
        self._fallback_count = 0

    async def route_and_generate(
        self,
        messages: List[Dict[str, str]],
        complexity: Optional[ComplexityLevel] = None,
        max_tokens: Optional[int] = None,
        temperature: float = 0.7,
        enable_fallback: bool = True,
    ) -> Dict[str, Any]:
        """
        Route query to appropriate LLM and generate response.

        Args:
            messages: Message history
            complexity: Optional pre-computed complexity (None = auto-classify)
            max_tokens: Max tokens to generate
            temperature: Sampling temperature
            enable_fallback: Enable fallback on errors

        Returns:
            Response dict with:
            {
                "content": str,
                "model_used": str,
                "complexity": str,
                "fallback_used": bool,
                "tokens": Dict[str, int],
            }
        """
        # Classify complexity if not provided
        if complexity is None:
            user_message = messages[-1]["content"] if messages else ""
            complexity = await self.classify_complexity(user_message)

        # Select model tier based on complexity
        tier = self._complexity_to_tier(complexity)

        # Try primary model
        try:
            response = await self._generate_with_tier(
                tier=tier,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )

            self._routing_decisions[tier] += 1

            return {
                "content": response,
                "model_used": tier.value,
                "complexity": complexity.value,
                "fallback_used": False,
                "tokens": {},  # TODO: Track token usage
            }

        except Exception as e:
            if not enable_fallback:
                raise

            # Fallback logic
            fallback_tier = self._get_fallback_tier(tier)

            if fallback_tier is None:
                raise RuntimeError(f"All models failed. Last error: {e}")

            # Try fallback model
            response = await self._generate_with_tier(
                tier=fallback_tier,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )

            self._fallback_count += 1
            self._routing_decisions[fallback_tier] += 1

            return {
                "content": response,
                "model_used": fallback_tier.value,
                "complexity": complexity.value,
                "fallback_used": True,
                "fallback_from": tier.value,
                "tokens": {},
            }

    async def classify_complexity(self, message: str) -> ComplexityLevel:
        """
        Classify query complexity using Utility LLM.

        Args:
            message: User message

        Returns:
            Complexity level
        """
        prompt = f"""Classify the complexity of this query.

Query: {message}

Complexity levels:
- simple: Factual questions, greetings, basic calculations
- moderate: Analysis, comparisons, multi-step reasoning
- complex: Strategic planning, deep analysis, creative tasks

Return ONLY one word: simple, moderate, or complex"""

        response = await self.models[ModelTier.UTILITY].generate(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=10,
            temperature=0.0,
        )

        complexity_str = response.strip().lower()

        # Map to enum
        if complexity_str == "simple":
            return ComplexityLevel.SIMPLE
        elif complexity_str == "moderate":
            return ComplexityLevel.MODERATE
        elif complexity_str == "complex":
            return ComplexityLevel.COMPLEX
        else:
            # Default to moderate if unclear
            return ComplexityLevel.MODERATE

    async def _generate_with_tier(
        self,
        tier: ModelTier,
        messages: List[Dict[str, str]],
        max_tokens: Optional[int],
        temperature: float,
    ) -> str:
        """
        Generate response with specific model tier.

        Args:
            tier: Model tier to use
            messages: Message history
            max_tokens: Max tokens
            temperature: Sampling temperature

        Returns:
            Generated response
        """
        llm = self.models[tier]

        response = await llm.generate(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )

        return response

    def _complexity_to_tier(self, complexity: ComplexityLevel) -> ModelTier:
        """
        Map complexity level to model tier.

        Args:
            complexity: Complexity level

        Returns:
            Model tier
        """
        mapping = {
            ComplexityLevel.SIMPLE: ModelTier.GAMMA,
            ComplexityLevel.MODERATE: ModelTier.BETA,
            ComplexityLevel.COMPLEX: ModelTier.ALPHA,
        }

        return mapping[complexity]

    def _get_fallback_tier(self, tier: ModelTier) -> Optional[ModelTier]:
        """
        Get fallback tier for given tier.

        Fallback hierarchy:
        Alpha → Beta → Gamma → None

        Args:
            tier: Current tier

        Returns:
            Fallback tier or None
        """
        fallback_map = {
            ModelTier.ALPHA: ModelTier.BETA,
            ModelTier.BETA: ModelTier.GAMMA,
            ModelTier.GAMMA: None,
            ModelTier.UTILITY: None,
        }

        return fallback_map.get(tier)

    def get_routing_stats(self) -> Dict[str, Any]:
        """
        Get routing statistics.

        Returns:
            Stats dict with model usage counts
        """
        total_requests = sum(self._routing_decisions.values())

        stats = {
            "total_requests": total_requests,
            "fallback_count": self._fallback_count,
            "model_usage": {
                tier.value: count
                for tier, count in self._routing_decisions.items()
            },
        }

        # Calculate percentages
        if total_requests > 0:
            stats["model_usage_percent"] = {
                tier.value: round((count / total_requests) * 100, 2)
                for tier, count in self._routing_decisions.items()
            }

        return stats

    def reset_stats(self) -> None:
        """Reset routing statistics."""
        self._routing_decisions = {tier: 0 for tier in ModelTier}
        self._fallback_count = 0


# Helper function to create router from config
def create_router_from_config(config: Any) -> LLMRouter:
    """
    Create LLMRouter from agent config.

    Args:
        config: AgentConfig object

    Returns:
        Initialized LLMRouter

    Example:
        ```python
        from skillgraph.config.loader import load_config

        config = load_config("agent.config.yml")
        router = create_router_from_config(config)

        response = await router.route_and_generate(
            messages=[{"role": "user", "content": "What's 2+2?"}]
        )
        ```
    """
    import os

    # Create LLMs for each tier
    alpha_llm = LLMFactory.create(
        provider=config.models.alpha.provider,
        model_name=config.models.alpha.model_name,
        api_key=os.getenv(f"{config.models.alpha.provider.upper()}_API_KEY"),
        **config.models.alpha.parameters,
    )

    beta_llm = LLMFactory.create(
        provider=config.models.beta.provider,
        model_name=config.models.beta.model_name,
        api_key=os.getenv(f"{config.models.beta.provider.upper()}_API_KEY"),
        **config.models.beta.parameters,
    )

    gamma_llm = LLMFactory.create(
        provider=config.models.gamma.provider,
        model_name=config.models.gamma.model_name,
        api_key=os.getenv(f"{config.models.gamma.provider.upper()}_API_KEY"),
        **config.models.gamma.parameters,
    )

    utility_llm = LLMFactory.create(
        provider=config.models.utility.provider,
        model_name=config.models.utility.model_name,
        api_key=os.getenv(f"{config.models.utility.provider.upper()}_API_KEY"),
        **config.models.utility.parameters,
    )

    return LLMRouter(
        alpha_llm=alpha_llm,
        beta_llm=beta_llm,
        gamma_llm=gamma_llm,
        utility_llm=utility_llm,
    )
