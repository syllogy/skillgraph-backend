"""
Message Planner - Decomposes user queries into message sequences

Uses Utility LLM to analyze queries and plan multi-message responses.

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""
import json
import logging
from typing import List, Optional, Dict, Any

from .message_types import MessageIntent
from ..llm.base import BaseLLM

logger = logging.getLogger(__name__)


class MessagePlanner:
    """
    Plans message sequences for complex queries.

    Analyzes user intent and determines:
    - How many messages to send
    - Which skills to execute
    - Which LLM tier to use for each message
    - Render mode (direct vs LLM synthesis)
    """

    def __init__(self, utility_llm: BaseLLM, skill_registry=None):
        """
        Initialize message planner.

        Args:
            utility_llm: Fast utility LLM for planning
            skill_registry: Optional skill registry for dynamic skill list
        """
        self.utility_llm = utility_llm
        self.skill_registry = skill_registry

    async def plan_messages(
        self,
        query: str,
        context: Optional[Dict[str, Any]] = None
    ) -> List[MessageIntent]:
        """
        Analyze query and plan message sequence.

        Args:
            query: User's query
            context: Optional conversation context

        Returns:
            List of MessageIntent objects representing planned messages
        """
        logger.info(f"[MESSAGE_PLANNER] Planning messages for query: {query[:100]}...")

        # Check for simple single-intent queries (fast path)
        if self._is_simple_query(query):
            logger.info(f"[MESSAGE_PLANNER]   Simple query detected, single message")
            return [MessageIntent(
                type="simple_response",
                complexity="simple",
                llm_tier="beta",  # Use beta for user-facing responses
                immediate=True
            )]

        # Complex query - use utility LLM to decompose
        try:
            intents = await self._decompose_query(query, context)
            logger.info(f"[MESSAGE_PLANNER]   ✓ Planned {len(intents)} messages")
            for i, intent in enumerate(intents, 1):
                logger.info(f"[MESSAGE_PLANNER]     Message {i}: type={intent.type}, "
                          f"skills={intent.requires_skills}, llm={intent.llm_tier}")
            return intents

        except Exception as e:
            logger.error(f"[MESSAGE_PLANNER]   ✗ Planning failed: {e}", exc_info=True)
            # Fallback to single message
            return [MessageIntent(
                type="fallback_response",
                complexity="medium",
                llm_tier="beta"
            )]

    def _get_available_skills(self) -> str:
        """
        Get list of available skills dynamically from registry.

        Returns:
            Formatted string listing available skills
        """
        if not self.skill_registry:
            # Fallback to hardcoded skills if registry not available
            return """- web_search: Search the web for current information, news, facts, research, latest updates
- calculator: Perform mathematical calculations
- location: Get location-based information"""

        all_skills = self.skill_registry.get_all()
        if not all_skills:
            return "No skills available"

        lines = []
        for skill in sorted(all_skills, key=lambda s: s.name):
            lines.append(f"- {skill.name}: {skill.description}")

        return "\n".join(lines)

    def _is_simple_query(self, query: str) -> bool:
        """
        Fast heuristic check for simple queries.

        Args:
            query: User's query

        Returns:
            True if query is simple (greeting, single question, etc.)
            False if query likely needs skills (even if short)
        """
        query_lower = query.lower().strip()

        # Check for skill keywords FIRST - these queries need skill planning
        skill_keywords = [
            "search", "find", "lookup", "google",
            "calculate", "compute", "math", "solve",
            "book", "reserve", "schedule", "ticket",
            "setup", "install", "create", "build",
            "how do i", "how to", "how can i",
            "what is", "what are", "tell me about",
            "show me", "give me", "get me",
            "latest", "recent", "current", "today",
            "documentation", "docs", "guide", "tutorial"
        ]

        if any(keyword in query_lower for keyword in skill_keywords):
            logger.info(f"[MESSAGE_PLANNER]   Query contains skill keyword, not simple")
            return False  # Not simple, needs skill analysis

        # Greetings - be more lenient (up to 10 words for greetings)
        greetings = ["hi", "hello", "hey", "good morning", "good evening", "howdy"]
        if any(query_lower.startswith(g) for g in greetings) and len(query.split()) <= 10:
            return True

        # Very short queries (no question mark)
        if len(query.split()) <= 5 and "?" not in query:
            return True

        # Simple questions without skill keywords - already checked above
        if query.count("?") == 1 and len(query.split()) <= 8:
            return True

        return False

    async def _decompose_query(
        self,
        query: str,
        context: Optional[Dict[str, Any]] = None
    ) -> List[MessageIntent]:
        """
        Use utility LLM to decompose query into intents.

        Args:
            query: User's query
            context: Optional context

        Returns:
            List of MessageIntent objects
        """
        # Get available skills dynamically
        available_skills = self._get_available_skills()

        prompt = f"""Analyze this user query and decompose it into a message sequence.

User Query: "{query}"

Identify all intents in the query. For each intent, determine:
1. Type (greeting, skill_task, clarification, etc.)
2. Complexity (simple, medium, complex)
3. Required skills (see available skills below)
4. Render mode:
   - "skill_result": Skill returns structured data for frontend rendering (searches, locations, lists) - USE THIS for web_search
   - "llm_synthesis": LLM synthesizes natural language response (calculations, explanations)
5. LLM tier (beta, alpha) - IMPORTANT: NEVER use "utility" for user-facing responses:
   - beta: Standard user responses, greetings, simple questions, calculations, most queries (DEFAULT)
   - alpha: High-stakes, deeply nuanced, personal/emotional events, complex reasoning

**AVAILABLE SKILLS:**
{available_skills}

**CRITICAL RULES:**
1. **ONE MESSAGE PER QUERY TYPE**: If the query asks for multiple things of the SAME TYPE (e.g., "pink shirts AND cafes" - both are searches), return ONE message that includes all required skills. The skills will handle multiple searches internally.

2. **SEPARATE MESSAGES ONLY FOR DIFFERENT ACTIONS**:
   - Greeting + Task: 2 messages (e.g., "Hello! Find restaurants")
   - Question + Follow-up: 2 messages (e.g., "What's the weather? Also remind me to...")

3. **DO NOT CREATE DUPLICATE MESSAGES**: Never create multiple messages with the same skills for one query.

**CRITICAL: DO NOT use skills for conversational questions!**
Questions about the AI itself, personal preferences, opinions, or general knowledge DO NOT need skills.

**NEVER use web_search for:**
- "Who made you?" / "Who created you?" → The AI knows this (built by Tejas from Fanpit Technologies)
- "What's my favorite color?" / "What do I like?" → Conversational, use conversation history
- "What can you do?" / "What are your capabilities?" → The AI knows its own features
- "How are you?" / "What do you think?" → Opinion/feeling questions
- General knowledge that doesn't require current data (e.g., "What is Python?")

**ONLY use web_search when:**
- User explicitly asks to search, find, or look up information
- User asks about "latest", "recent", "current", "news", "today", "this week"
- User needs real-time information (weather, stocks, events, prices)
- User wants factual data that changes frequently

Examples:

Query: "What is the latest news about AI?"
Intents:
[
  {{"type": "skill_task", "complexity": "medium", "requires_skills": ["web_search"], "render_mode": "skill_result", "llm_tier": "beta", "wait_for_skills": true}}
]

Query: "What's happening in tech today?"
Intents:
[
  {{"type": "skill_task", "complexity": "medium", "requires_skills": ["web_search"], "render_mode": "skill_result", "llm_tier": "beta", "wait_for_skills": true}}
]

Query: "Hello! Find pen stores near me"
Intents:
[
  {{"type": "greeting", "complexity": "simple", "requires_skills": [], "render_mode": "llm_synthesis", "llm_tier": "beta", "immediate": true}},
  {{"type": "skill_task", "complexity": "medium", "requires_skills": ["web_search", "location"], "render_mode": "skill_result", "llm_tier": "beta", "wait_for_skills": true}}
]

Query: "Calculate 25% of 847 and explain how"
Intents:
[
  {{"type": "skill_task", "complexity": "simple", "requires_skills": ["calculator"], "render_mode": "llm_synthesis", "llm_tier": "beta", "wait_for_skills": true}}
]

Query: "Search for restaurants in Paris"
Intents:
[
  {{"type": "skill_task", "complexity": "medium", "requires_skills": ["web_search"], "render_mode": "skill_result", "llm_tier": "beta", "wait_for_skills": true}}
]

Query: "Find pink shirts in Chennai and cafes in Alwarpet"
Intents:
[
  {{"type": "skill_task", "complexity": "medium", "requires_skills": ["web_search"], "render_mode": "skill_result", "llm_tier": "beta", "wait_for_skills": true}}
]
(CORRECT: ONE message, web_search handles both searches internally)

Query: "Find restaurants AND calculate 20% tip on $50"
Intents:
[
  {{"type": "skill_task", "complexity": "medium", "requires_skills": ["web_search"], "render_mode": "skill_result", "llm_tier": "beta", "wait_for_skills": true}},
  {{"type": "skill_task", "complexity": "simple", "requires_skills": ["calculator"], "render_mode": "llm_synthesis", "llm_tier": "beta", "wait_for_skills": true}}
]
(CORRECT: TWO messages, different skill types)

Query: "Wassup!?
hows it goin!?"
Intents:
[
  {{"type": "greeting", "complexity": "simple", "requires_skills": [], "render_mode": "llm_synthesis", "llm_tier": "beta", "immediate": true}}
]
(CORRECT: ONE message for multiple greetings of the SAME TYPE - they are batched together)

Query: "hey
hi
hello"
Intents:
[
  {{"type": "greeting", "complexity": "simple", "requires_skills": [], "render_mode": "llm_synthesis", "llm_tier": "beta", "immediate": true}}
]
(CORRECT: ONE message, multiple greetings should be treated as one)

Query: "Who made you? What's my favorite color?"
Intents:
[
  {{"type": "clarification", "complexity": "medium", "requires_skills": [], "render_mode": "llm_synthesis", "llm_tier": "beta", "immediate": true}}
]
(CORRECT: NO SKILLS - These are conversational questions that can be answered from knowledge and conversation history)

Query: "What can you help me with?"
Intents:
[
  {{"type": "simple_response", "complexity": "simple", "requires_skills": [], "render_mode": "llm_synthesis", "llm_tier": "beta", "immediate": true}}
]
(CORRECT: NO SKILLS - The AI knows its own capabilities)

Now analyze this query and return ONLY valid JSON array of intents:
"{query}"

Return JSON array only, no explanation:"""

        logger.info(f"[MESSAGE_PLANNER] ═══════════════════════════════")
        logger.info(f"[MESSAGE_PLANNER] SENDING PROMPT TO UTILITY LLM")
        logger.info(f"[MESSAGE_PLANNER] Query to decompose: {query}")
        logger.info(f"[MESSAGE_PLANNER] ═══════════════════════════════")

        response = await self.utility_llm.generate(
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=500
        )

        logger.info(f"[MESSAGE_PLANNER] ═══════════════════════════════")
        logger.info(f"[MESSAGE_PLANNER] UTILITY LLM RESPONSE RECEIVED")
        logger.info(f"[MESSAGE_PLANNER] Raw response: {response.content}")
        logger.info(f"[MESSAGE_PLANNER] ═══════════════════════════════")

        # Parse response
        content = response.content.strip()

        # Try to extract JSON from response
        try:
            # Remove markdown code blocks if present
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0].strip()
            elif "```" in content:
                content = content.split("```")[1].split("```")[0].strip()

            # Extract JSON array from text (handles "Here is the JSON: [...]" format)
            json_start = content.find('[')
            json_end = content.rfind(']') + 1
            if json_start != -1 and json_end > json_start:
                json_str = content[json_start:json_end]
            else:
                json_str = content

            intents_data = json.loads(json_str)

            # Convert to MessageIntent objects
            intents = []
            for i, data in enumerate(intents_data, 1):
                intent = MessageIntent(
                    type=data.get("type", "unknown"),
                    complexity=data.get("complexity", "medium"),
                    requires_skills=data.get("requires_skills", []),
                    render_mode=data.get("render_mode", "llm_synthesis"),
                    llm_tier=data.get("llm_tier", "beta"),
                    immediate=data.get("immediate", False),
                    wait_for_skills=data.get("wait_for_skills", False),
                    metadata={"message_number": i}
                )
                intents.append(intent)

            return intents

        except json.JSONDecodeError as e:
            logger.error(f"[MESSAGE_PLANNER] Failed to parse LLM response: {content}")
            # Fallback: single message
            return [MessageIntent(
                type="skill_task",
                complexity="medium",
                llm_tier="beta"
            )]
