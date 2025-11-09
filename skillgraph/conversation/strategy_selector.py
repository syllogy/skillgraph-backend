"""
Conversation Strategy Selector - Determines conversation strategy using utility LLM.

Classifies conversations on first 2 messages:
- DETAILED: Complex conversations requiring full history and summarization
- LIGHTWEIGHT: Simple stateless queries, keep only last 5 messages

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""
import json
import logging
from typing import Literal, Optional

from ..llm.base import BaseLLM

logger = logging.getLogger(__name__)

ConversationStrategy = Literal["detailed", "lightweight"]


class StrategySelector:
    """
    Selects conversation strategy using utility LLM.

    Strategy is determined ONCE on first 2 messages, then applied throughout conversation.
    """

    def __init__(self, utility_llm: BaseLLM):
        """
        Initialize strategy selector.

        Args:
            utility_llm: Utility LLM for strategy classification
        """
        self.utility_llm = utility_llm

    async def select_strategy(
        self,
        user_message: str,
        message_count: int,
        previous_message: Optional[str] = None,
    ) -> ConversationStrategy:
        """
        Select conversation strategy based on first 2 messages.

        Args:
            user_message: Current user message
            message_count: Number of messages in conversation (including current)
            previous_message: Previous message if this is message 2

        Returns:
            "detailed" or "lightweight"
        """
        logger.info(f"[STRATEGY_SELECTOR] Selecting conversation strategy")
        logger.info(f"[STRATEGY_SELECTOR]   Message count: {message_count}")

        # Only classify on first 2 messages
        if message_count > 2:
            logger.warning(f"[STRATEGY_SELECTOR]   ⚠ Strategy selection should only happen on first 2 messages")
            return "lightweight"

        context = ""
        if message_count == 2 and previous_message:
            context = f"Previous message: \"{previous_message}\"\n\n"

        prompt = f"""Analyze this conversation and determine the appropriate conversation strategy.

{context}Current message: "{user_message}"

**DETAILED Strategy:**
- Complex conversations requiring full history
- Use cases:
  - Troubleshooting and debugging
  - Multi-step problem solving
  - Analysis requiring past context
  - Conversations with evolving state
  - "Why are my sales down?" (needs history)
  - "Help me debug this code" (needs multiple exchanges)
- Behavior: Keep last 5 messages + summarize older messages after 10 total

**LIGHTWEIGHT Strategy:**
- Simple stateless queries
- Use cases:
  - Simple Q&A (factual questions)
  - Lookups and searches
  - Casual greetings
  - One-off questions
  - "What's the weather?" (stateless)
  - "Hello" (casual)
- Behavior: Keep only last 5 messages, no summarization

Analyze the conversation intent and classify.

CRITICAL: Return ONLY valid JSON, no explanations.

Return JSON:
{{
  "strategy": "detailed|lightweight",
  "reasoning": "brief explanation"
}}

JSON Output:"""

        try:
            messages = [{"role": "user", "content": prompt}]
            response = await self.utility_llm.generate(messages, temperature=0.1)

            # Parse JSON response
            content_text = response.content.strip()

            # Handle markdown code blocks
            if content_text.startswith("```"):
                content_text = content_text.split("```")[1]
                if content_text.startswith("json"):
                    content_text = content_text[4:]

            # Extract JSON
            first_brace = content_text.find('{')
            last_brace = content_text.rfind('}')

            if first_brace != -1 and last_brace != -1:
                content_text = content_text[first_brace:last_brace+1]

            result = json.loads(content_text.strip())
            strategy = result.get("strategy", "lightweight")
            reasoning = result.get("reasoning", "")

            logger.info(f"[STRATEGY_SELECTOR]   ✓ Strategy selected: {strategy.upper()}")
            logger.info(f"[STRATEGY_SELECTOR]   Reasoning: {reasoning}")

            return strategy

        except Exception as e:
            logger.error(f"[STRATEGY_SELECTOR]   ✗ Strategy selection failed: {e}")
            logger.warning(f"[STRATEGY_SELECTOR]   Defaulting to 'lightweight'")
            return "lightweight"

    async def should_upgrade_strategy(
        self,
        current_strategy: str,
        user_message: str,
        recent_messages: list[dict],
        message_count: int,
    ) -> tuple[bool, str]:
        """
        Check if conversation strategy should be upgraded from lightweight to detailed.

        Args:
            current_strategy: Current conversation strategy
            user_message: Current user message
            recent_messages: Recent conversation messages (last 3-5)
            message_count: Total number of messages in conversation

        Returns:
            Tuple of (should_upgrade: bool, reasoning: str)
        """
        # Only lightweight conversations can be upgraded
        if current_strategy != "lightweight":
            return False, "Already detailed strategy"

        # Only check after at least 3 messages
        if message_count < 3:
            return False, "Too few messages to determine upgrade need"

        # Check every 3 messages after initial selection
        if message_count % 3 != 0:
            return False, "Not at upgrade checkpoint"

        logger.info(f"[STRATEGY_SELECTOR] Checking if strategy should upgrade to DETAILED...")
        logger.info(f"[STRATEGY_SELECTOR]   Current: {current_strategy.upper()}")
        logger.info(f"[STRATEGY_SELECTOR]   Message count: {message_count}")

        # Build context from recent messages
        context_parts = []
        for msg in recent_messages[-3:]:  # Last 3 messages
            role = msg.get("role", "unknown")
            content = msg.get("content", "")[:100]  # Truncate
            context_parts.append(f"{role.upper()}: {content}...")

        recent_context = "\n".join(context_parts)

        prompt = f"""Analyze this conversation and determine if it should be upgraded from LIGHTWEIGHT to DETAILED strategy.

**Recent conversation context:**
{recent_context}

**Current user message:** "{user_message}"

**Upgrade to DETAILED if:**
- User is asking follow-up questions that require context from earlier in the conversation
- Conversation is evolving into a multi-step problem-solving session
- User references previous exchanges ("as we discussed", "like you said before")
- Conversation requires maintaining state across multiple exchanges
- User is troubleshooting or debugging something

**Stay LIGHTWEIGHT if:**
- User is still asking independent, unrelated questions
- No need for conversation history or context
- Each query stands alone

CRITICAL: Return ONLY valid JSON, no explanations.

Return JSON:
{{
  "should_upgrade": true|false,
  "reasoning": "brief explanation"
}}

JSON Output:"""

        try:
            messages = [{"role": "user", "content": prompt}]
            response = await self.utility_llm.generate(messages, temperature=0.1)

            # Parse JSON response
            content_text = response.content.strip()

            # Handle markdown code blocks
            if content_text.startswith("```"):
                content_text = content_text.split("```")[1]
                if content_text.startswith("json"):
                    content_text = content_text[4:]

            # Extract JSON
            first_brace = content_text.find('{')
            last_brace = content_text.rfind('}')

            if first_brace != -1 and last_brace != -1:
                content_text = content_text[first_brace:last_brace+1]

            result = json.loads(content_text.strip())
            should_upgrade = result.get("should_upgrade", False)
            reasoning = result.get("reasoning", "")

            if should_upgrade:
                logger.info(f"[STRATEGY_SELECTOR]   ✓ UPGRADE RECOMMENDED: {reasoning}")
            else:
                logger.info(f"[STRATEGY_SELECTOR]   Staying lightweight: {reasoning}")

            return should_upgrade, reasoning

        except Exception as e:
            logger.error(f"[STRATEGY_SELECTOR]   ✗ Strategy upgrade check failed: {e}")
            return False, f"Error checking upgrade: {e}"
