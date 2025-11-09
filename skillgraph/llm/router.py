"""
LLM Router for routing requests based on complexity and strategy.

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""

from typing import Optional, Tuple
import json
import logging

from ..config.models import AgentConfig
from .base import BaseLLM
from .factory import LLMFactory

# Configure logger
logger = logging.getLogger(__name__)


class LLMRouter:
    """
    Routes LLM requests based on complexity and configured strategy.

    Supports complexity-based routing and fallback handling.
    """

    def __init__(self, config: AgentConfig, db_session=None) -> None:
        """
        Initialize LLM router.

        Args:
            config: Agent configuration
            db_session: Optional database session for token tracking
        """
        self.config = config
        self.factory = LLMFactory(config, db_session)

    def route(
        self,
        complexity: str = "medium",
        preferred_model: Optional[str] = None
    ) -> BaseLLM:
        """
        Route request to appropriate LLM based on complexity.

        Args:
            complexity: Query complexity (simple, medium, complex)
            preferred_model: Optional preferred model alias to use

        Returns:
            BaseLLM instance to handle the request

        Raises:
            ValueError: If routing fails
        """
        # If preferred model specified, use it
        if preferred_model:
            return self.factory.create_llm(preferred_model)

        # Route based on strategy
        strategy = self.config.routing.strategy

        if strategy == "complexity_based":
            return self._route_by_complexity(complexity)
        elif strategy == "round_robin":
            return self._route_round_robin()
        elif strategy == "cost_optimized":
            return self._route_cost_optimized(complexity)
        else:
            # Default to alpha model
            return self.factory.create_llm("alpha")

    def _route_by_complexity(self, complexity: str) -> BaseLLM:
        """
        Route based on query complexity.

        Args:
            complexity: Query complexity level

        Returns:
            BaseLLM instance
        """
        # Get model alias from complexity mapping
        model_alias = self.config.routing.complexity_mapping.get(complexity)

        if not model_alias:
            # Fall back to first fallback model
            model_alias = self.config.routing.fallbacks[0]
            logger.warning(f"[LLM_ROUTER] No mapping for complexity '{complexity}', using fallback: {model_alias}")

        llm = self.factory.create_llm(model_alias)

        # Log detailed routing decision
        logger.info(f"[LLM_ROUTER] ════════════════════════════════════════")
        logger.info(f"[LLM_ROUTER] ROUTING DECISION")
        logger.info(f"[LLM_ROUTER]   Complexity: {complexity.upper()}")
        logger.info(f"[LLM_ROUTER]   Model Tier: {model_alias.upper()}")
        logger.info(f"[LLM_ROUTER]   Model Name: {llm.model}")
        logger.info(f"[LLM_ROUTER]   Provider: {llm.provider}")
        logger.info(f"[LLM_ROUTER]   Supports Caching: {getattr(self.config.models.get(model_alias), 'supports_caching', False)}")
        logger.info(f"[LLM_ROUTER] ════════════════════════════════════════")

        return llm

    def _route_round_robin(self) -> BaseLLM:
        """
        Route using round-robin across available models.

        Returns:
            BaseLLM instance
        """
        # Simple round-robin implementation
        # In production, this would maintain state across requests
        available_models = list(self.config.models.keys())
        if not available_models:
            raise ValueError("No models configured")

        # For now, just use first model
        # TODO: Implement proper round-robin with state management
        return self.factory.create_llm(available_models[0])

    def _route_cost_optimized(self, complexity: str) -> BaseLLM:
        """
        Route with cost optimization in mind.

        Uses cheaper models for simple queries, expensive models for complex ones.

        Args:
            complexity: Query complexity level

        Returns:
            BaseLLM instance
        """
        # Cost optimization prioritizes cheaper models
        # Simple queries -> utility model
        # Medium queries -> beta model (open source via Together)
        # Complex queries -> alpha model (Claude)

        if complexity == "simple":
            # Try utility first, fall back to beta
            return self.factory.create_llm("utility")
        elif complexity == "medium":
            # Beta (open source) is cost-effective
            return self.factory.create_llm("beta")
        else:
            # Complex queries need best model
            return self.factory.create_llm("alpha")

    def get_fallback(self, failed_model: str) -> Optional[BaseLLM]:
        """
        Get fallback LLM when a model fails.

        Args:
            failed_model: Alias of the model that failed

        Returns:
            Fallback BaseLLM instance, or None if no fallback available
        """
        fallbacks = self.config.routing.fallbacks

        # Find index of failed model
        try:
            current_index = fallbacks.index(failed_model)
            # Get next fallback
            if current_index + 1 < len(fallbacks):
                next_fallback = fallbacks[current_index + 1]
                return self.factory.create_llm(next_fallback)
        except ValueError:
            # Failed model not in fallback list, use first fallback
            if fallbacks:
                return self.factory.create_llm(fallbacks[0])

        return None

    def get_utility_model(self) -> BaseLLM:
        """
        Get the utility model for lightweight tasks.

        Returns:
            BaseLLM instance for utility model
        """
        return self.factory.create_llm("utility")

    async def classify_complexity(self, user_message: str, context: Optional[dict] = None) -> str:
        """
        Classify query complexity using utility LLM.

        Complexity levels:
        - simple: Greetings, basic questions, simple responses (Gamma/Utility model)
        - medium: Standard queries, moderate reasoning (Beta model)
        - complex: Multi-step reasoning, analysis, code generation (Alpha model)

        Args:
            user_message: User's message to classify
            context: Optional context (subject, object, history)

        Returns:
            Complexity level: "simple", "medium", or "complex"
        """
        logger.info(f"[LLM_ROUTER] Classifying query complexity")
        logger.info(f"[LLM_ROUTER]   Query: {user_message[:100]}...")

        # Get utility model for fast classification
        utility_llm = self.get_utility_model()

        classification_prompt = f"""Classify the complexity of this user query.

User Query: "{user_message}"

Classification criteria:
- SIMPLE: Greetings (hi, hello), acknowledgments (thanks, ok), simple questions with obvious answers, casual conversation
- MEDIUM: Standard questions requiring moderate reasoning, data retrieval, basic analysis, typical business queries
- COMPLEX: Multi-step reasoning, deep analysis, code generation, complex problem-solving, requires advanced capabilities

CRITICAL: Return ONLY valid JSON, no explanations or extra text.

Return JSON:
{{
  "complexity": "simple|medium|complex",
  "reasoning": "brief explanation"
}}

JSON Output (no explanation):"""

        logger.info(f"[LLM_ROUTER] Sending classification prompt to utility LLM")

        try:
            messages = [{"role": "user", "content": classification_prompt}]
            response = await utility_llm.generate(messages, temperature=0.1)

            # Parse JSON response
            content = response.content.strip()

            # Handle markdown code blocks
            if content.startswith("```"):
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:]

            # Extract only JSON part (find first { to last })
            first_brace = content.find('{')
            last_brace = content.rfind('}')

            if first_brace != -1 and last_brace != -1:
                content = content[first_brace:last_brace+1]

            classification = json.loads(content.strip())
            complexity = classification.get("complexity", "medium")
            reasoning = classification.get("reasoning", "")

            logger.info(f"[LLM_ROUTER]   ✓ Classified as: {complexity}")
            logger.info(f"[LLM_ROUTER]   Reasoning: {reasoning}")

            return complexity

        except Exception as e:
            logger.error(f"[LLM_ROUTER]   ✗ Classification failed: {e}")
            logger.warning(f"[LLM_ROUTER]   Defaulting to 'medium' complexity")
            return "medium"

    async def route_and_generate(
        self,
        messages: list[dict],
        user_message: str,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        context: Optional[dict] = None
    ) -> Tuple[any, str]:
        """
        Classify query complexity, route to appropriate LLM, and generate response.

        This is the main method to use instead of calling primary_llm.generate() directly.

        Fallback chain: Beta → Alpha → Alpha (retry)
        - If Beta/medium fails → try Alpha
        - If Alpha fails → retry Alpha once

        Args:
            messages: List of message dicts for LLM
            user_message: Original user message (for classification)
            temperature: Generation temperature
            max_tokens: Max tokens to generate
            context: Optional context for classification

        Returns:
            Tuple of (llm_response, complexity)
        """
        logger.info(f"[LLM_ROUTER] route_and_generate() called")

        # 1. Classify complexity
        complexity = await self.classify_complexity(user_message, context)

        # 2. Route to appropriate LLM
        selected_llm = self.route(complexity=complexity)

        logger.info(f"[LLM_ROUTER]   Complexity: {complexity}")
        logger.info(f"[LLM_ROUTER]   Selected LLM: {selected_llm.model}")
        logger.info(f"[LLM_ROUTER]   Provider: {selected_llm.provider}")

        # 3. Generate response with fallback chain
        last_error = None

        # Try primary selected LLM (Beta for medium, Alpha for complex)
        try:
            logger.info(f"[LLM_ROUTER]   Generating response with primary LLM...")
            llm_response = await selected_llm.generate(
                messages,
                temperature=temperature,
                max_tokens=max_tokens
            )
            logger.info(f"[LLM_ROUTER]   ✓ Response generated ({len(llm_response.content)} chars)")
            return llm_response, complexity
        except Exception as e:
            last_error = e
            logger.error(f"[LLM_ROUTER]   ✗ Primary LLM failed: {e}")

        # Fallback to Alpha if primary was Beta
        if complexity == "medium":  # Beta failed, try Alpha
            try:
                logger.info(f"[LLM_ROUTER]   Falling back to Alpha LLM...")
                alpha_llm = self.factory.create_llm("alpha")
                llm_response = await alpha_llm.generate(
                    messages,
                    temperature=temperature,
                    max_tokens=max_tokens
                )
                logger.info(f"[LLM_ROUTER]   ✓ Response generated with Alpha fallback ({len(llm_response.content)} chars)")
                return llm_response, "complex"  # Updated complexity
            except Exception as e:
                last_error = e
                logger.error(f"[LLM_ROUTER]   ✗ Alpha fallback failed: {e}")

        # Final retry: Alpha (if Alpha was primary or Beta→Alpha failed)
        try:
            logger.info(f"[LLM_ROUTER]   Final retry with Alpha LLM...")
            alpha_llm = self.factory.create_llm("alpha")
            llm_response = await alpha_llm.generate(
                messages,
                temperature=temperature,
                max_tokens=max_tokens
            )
            logger.info(f"[LLM_ROUTER]   ✓ Response generated with Alpha retry ({len(llm_response.content)} chars)")
            return llm_response, "complex"
        except Exception as e:
            last_error = e
            logger.error(f"[LLM_ROUTER]   ✗ Final Alpha retry failed: {e}")

        # All attempts failed
        logger.error(f"[LLM_ROUTER]   ✗✗✗ ALL LLM GENERATION ATTEMPTS FAILED ✗✗✗")
        raise RuntimeError(f"All LLM generation attempts failed. Last error: {last_error}")
