"""
LLM Tier Selector - Smart LLM tier selection based on query importance

Uses utility LLM to analyze query importance and select appropriate tier:
- Alpha (Claude Sonnet 4.5): High-stakes, nuanced, personal events
- Beta (DeepSeek V3.1): Standard responses, good quality

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""
import logging
from typing import Optional, Dict, Any

from ..llm.base import BaseLLM

logger = logging.getLogger(__name__)


class LLMTierSelector:
    """
    Selects appropriate LLM tier for user-facing responses.

    Uses utility LLM to analyze:
    - Query importance (casual vs high-stakes)
    - Nuance requirements (simple vs complex reasoning)
    - Personal vs factual content
    """

    def __init__(self, utility_llm: BaseLLM):
        """
        Initialize tier selector.

        Args:
            utility_llm: Fast utility LLM for classification
        """
        self.utility_llm = utility_llm

    async def select_tier(
        self,
        query: str,
        intent_type: str,
        context: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Select LLM tier for response generation.

        Args:
            query: User query
            intent_type: Type of intent (greeting, skill_task, etc.)
            context: Optional conversation context

        Returns:
            LLM tier: "alpha" or "beta"
        """
        logger.info(f"[LLM_TIER_SELECTOR] Analyzing query for tier selection...")

        # Fast path for known patterns
        fast_tier = self._fast_path_tier(query, intent_type)
        if fast_tier:
            logger.info(f"[LLM_TIER_SELECTOR]   ✓ Fast path → {fast_tier}")
            return fast_tier

        # Use utility LLM to classify
        tier = await self._classify_with_llm(query, intent_type, context)
        logger.info(f"[LLM_TIER_SELECTOR]   ✓ LLM classification → {tier}")

        return tier

    def _fast_path_tier(self, query: str, intent_type: str) -> Optional[str]:
        """
        Fast path tier selection based on heuristics.

        Args:
            query: User query
            intent_type: Intent type

        Returns:
            Tier if fast path applies, None otherwise
        """
        query_lower = query.lower().strip()

        # Greetings → Beta
        greetings = ["hi", "hello", "hey", "good morning", "good evening", "how are you"]
        if any(query_lower.startswith(g) for g in greetings) and len(query.split()) <= 5:
            return "beta"

        # Simple factual queries → Beta
        simple_factual = ["what is", "who is", "when is", "where is", "how many"]
        if any(query_lower.startswith(s) for s in simple_factual):
            return "beta"

        # No fast path
        return None

    async def _classify_with_llm(
        self,
        query: str,
        intent_type: str,
        context: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Use utility LLM to classify query importance and select tier.

        Args:
            query: User query
            intent_type: Intent type
            context: Optional context

        Returns:
            LLM tier: "alpha" or "beta"
        """
        prompt = f"""Analyze this user query and determine the appropriate LLM tier for response generation.

Query: "{query}"
Intent Type: {intent_type}

**LLM Tier Selection:**

**ALPHA (Claude Sonnet 4.5)** - Use for:
- High-stakes decisions (financial, medical, legal, career)
- Personal/emotional situations (relationships, family, grief, anxiety)
- Nuanced reasoning (ethical dilemmas, complex trade-offs)
- Creative work requiring originality (writing, design, art)
- Important events (weddings, interviews, presentations)

**BETA (DeepSeek V3.1)** - Use for:
- Standard queries (information, explanations, how-to)
- Factual questions (definitions, dates, places)
- Simple reasoning (calculations, comparisons)
- Casual conversation (greetings, small talk)
- Technical tasks (code, data, searches)

**Examples:**

Query: "Help me write a resignation letter"
Tier: ALPHA (career, important, personal)

Query: "Find restaurants near me"
Tier: BETA (factual, straightforward)

Query: "How do I tell my partner I'm not happy?"
Tier: ALPHA (relationship, emotional, nuanced)

Query: "Calculate 25% of 847"
Tier: BETA (simple calculation)

Query: "Should I accept this job offer? It pays more but requires relocation"
Tier: ALPHA (career, complex trade-offs)

Query: "What's the weather in Paris?"
Tier: BETA (factual)

Respond with ONLY "ALPHA" or "BETA":"""

        try:
            logger.info(f"[LLM_TIER_SELECTOR] ═══════════════════════════════")
            logger.info(f"[LLM_TIER_SELECTOR] SENDING TO UTILITY LLM")
            logger.info(f"[LLM_TIER_SELECTOR] Query: {query}")
            logger.info(f"[LLM_TIER_SELECTOR] Intent Type: {intent_type}")
            logger.info(f"[LLM_TIER_SELECTOR] ═══════════════════════════════")

            response = await self.utility_llm.generate(
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=20
            )

            tier = response.content.strip().upper()

            logger.info(f"[LLM_TIER_SELECTOR] ═══════════════════════════════")
            logger.info(f"[LLM_TIER_SELECTOR] UTILITY LLM RESPONSE")
            logger.info(f"[LLM_TIER_SELECTOR] Raw response: {response.content}")
            logger.info(f"[LLM_TIER_SELECTOR] Parsed tier: {'alpha' if 'ALPHA' in tier else 'beta'}")
            logger.info(f"[LLM_TIER_SELECTOR] ═══════════════════════════════")

            if "ALPHA" in tier:
                return "alpha"
            else:
                return "beta"

        except Exception as e:
            logger.error(f"[LLM_TIER_SELECTOR] Error in LLM classification: {e}")
            # Default to beta on error (safer, cheaper)
            return "beta"

    def explain_tier_selection(self, tier: str, query: str) -> str:
        """
        Generate explanation for tier selection (for debugging/logging).

        Args:
            tier: Selected tier
            query: User query

        Returns:
            Explanation string
        """
        if tier == "alpha":
            return f"Selected ALPHA tier for query '{query[:50]}...' - High importance/nuance detected"
        else:
            return f"Selected BETA tier for query '{query[:50]}...' - Standard query"
