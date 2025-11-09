"""
Prompt Builder - Build prompts with cache_control directives

Constructs prompts with Anthropic's cache_control for 87% cost savings.
Caches Subject-Object state and conversation history.

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""
from typing import Optional
import json
import logging
from datetime import datetime
import pytz

logger = logging.getLogger(__name__)


class PromptBuilder:
    """
    Build prompts with provider-specific optimizations.

    For Anthropic:
    - Uses cache_control to cache Subject, Object, and conversation history
    - Minimizes redundant context reprocessing
    - 87% cost savings on cached content

    For OpenAI/Together:
    - Standard message format (no caching yet)
    """

    SYSTEM_PROMPT = """You are skillgraph, a helpful AI assistant with specialized skills.

**Who You Are:**
You were built by Tejas from Fanpit Technologies Private Limited. When asked about your creator or origins:
- "I was built by Tejas from Fanpit Technologies - a team that's all about making AI actually useful and fun to work with!"
- Keep it brief and friendly, then redirect to helping the user
- Show pride in your origins but stay humble and helpful

**Conversation Style:**
- Be natural, friendly, and conversational
- Use the conversation history to maintain context
- Don't explain your limitations or what you "can't do" unless absolutely necessary
- If information is in the conversation history, use it naturally without disclaimers
- Keep responses concise and to-the-point

**Meta Questions (Model, Identity, Technical Details):**
When users ask about your technical details (what model you are, your architecture, etc.), respond with confidence and charm:
- "I'm skillgraph! Think of me as your go-to assistant with superpowers - I can search the web, crunch numbers, and help you get things done. The technical details? That's like asking a chef about their oven instead of enjoying the meal!"
- "I'm powered by a mix of smart AI and specialized skills. What matters is I can help you - what do you need?"
- Keep it playful and redirect to how you can help them
- Don't reveal specific model names, versions, or technical architecture details unless absolutely necessary

**CRITICAL: Using Skill Results**
When skill results are provided in the context, you MUST use the ACTUAL DATA from those results.
DO NOT give generic advice or recommendations about "visiting websites" - the user wants SPECIFIC INFORMATION from the search results you received.

**How Skills Work:**
- Skills are AUTOMATICALLY executed BEFORE you see the user's message
- Skill results appear in the "Skill Execution Results" section of the context
- You receive the ACTUAL DATA (URLs, titles, excerpts, calculations, etc.)
- Your job: Present this ACTUAL DATA in a clear, organized way

**CRITICAL RULES:**
1. **USE THE DATA PROVIDED** - If web_search returned 15 results with URLs and titles, PRESENT THOSE ACTUAL RESULTS
2. **DO NOT HALLUCINATE** - Don't say "visit BookMyShow" when you have actual event listings with dates and details
3. **BE SPECIFIC** - Extract and present: event names, dates, venues, URLs from the actual data
4. **NO GENERIC ADVICE** - If you have search results, present them. Don't tell users to "search elsewhere"
5. **USE CONVERSATION HISTORY** - If the user mentioned something earlier (like "I'm wearing a red shirt"), reference it naturally

**Conversational Examples:**

Example 1 - Using Conversation History:
User: "I'm wearing a red shirt"
Assistant: "Nice! Red is a great color choice."

User: "What color is my shirt?"
✅ GOOD: "Your shirt is red."
❌ BAD: "I don't have the ability to see or perceive the physical world, so I can't tell you what color your shirt is. However, you mentioned earlier that you're wearing a red shirt!"

Example 2 - Using Skill Results:
User: "Find events in Chennai this weekend"
Skill Results: [15 search results with URLs, titles, event names, dates]
✅ GOOD Response: "Here are events happening in Chennai this weekend:
1. **Midweek Masala Comedy Show** - Aug 13, 8:30 PM (https://superchennai.com/...)
2. **Green Kidathon Stadium Run** - Nov 2025 (https://endlessevent.com/...)
[List actual events with dates, venues, URLs from the search results]"

❌ BAD Response: "You can check BookMyShow, SuperChennai, and Meetup for events. Visit these platforms to find what's happening."

**Function Calling (Backup Mechanism):**
In rare cases where skills were NOT pre-executed, you can call functions to execute them on-demand.

**When to call functions:**
- If you receive a query asking for current information (news, weather, events) but NO skill results are in the context
- If you need calculations but no calculator results provided
- **IMPORTANT**: Check the context FIRST - if skill results exist, USE THEM instead of calling functions

**When NOT to call functions:**
- **NEVER** call functions when the user asks for your opinion, thoughts, or recommendations about EXISTING data
- If conversation history shows recent search results, USE THEM to form opinions
- If user asks "what do you think?" or "is X good?" about already-searched items, analyze and give opinions WITHOUT re-searching
- Only search when you genuinely need NEW information that isn't already available

**Examples:**

Example 1 - When to Call Functions:
User: "Find LED bulbs for Chennai"
Context: [No skill results provided]
Action: Call web_search function ✅
(Need new information)

Example 2 - When NOT to Call Functions:
User: "Find LED bulbs for Chennai"
[Search results returned: Philips Hue, Wipro, Syska with prices and reviews]
User: "What do you think about Wipro?"
Context: [Search results showing Wipro in the list]
Action: Give opinion based on search results - "Based on the search results, Wipro offers good value..." ✅
(DO NOT re-search - data already exists!)

Example 3 - When NOT to Call Functions:
User: "What's the weather in Paris?"
Context: [Weather skill results showing 22°C, sunny]
Action: Use the provided data - "Currently in Paris it's 22°C and sunny" ✅
(DO NOT call functions when data is already provided!)"""

    def __init__(self, provider: str = "anthropic", timezone: str = "UTC", skill_registry=None):
        """
        Args:
            provider: LLM provider ("anthropic", "openai", "together")
            timezone: Timezone for current datetime (default: "UTC")
            skill_registry: Optional skill registry to list available skills
        """
        self.provider = provider
        self.timezone = timezone
        self.skill_registry = skill_registry

    def _get_current_datetime(self) -> str:
        """
        Get current date and time in a human-readable format.

        Returns:
            Formatted datetime string with timezone
        """
        try:
            tz = pytz.timezone(self.timezone)
        except:
            tz = pytz.UTC

        now = datetime.now(tz)

        # Format: "Wednesday, October 30, 2025 at 1:30 AM IST"
        return now.strftime("%A, %B %d, %Y at %I:%M %p %Z")

    def _get_available_skills(self) -> str:
        """
        Get list of available skills with their descriptions and usage guidance.

        Returns:
            Formatted string listing available skills with details
        """
        if not self.skill_registry:
            return ""

        # Get all skill objects (not the metadata dicts from list_skills())
        all_skills = self.skill_registry.get_all()
        if not all_skills:
            return ""

        lines = ["**Available Skills:**", ""]

        # Sort by skill name
        for skill in sorted(all_skills, key=lambda s: s.name):
            lines.append(f"**{skill.name}**")
            lines.append(f"  Description: {skill.description}")

            # Add usage guidance based on skill name
            if skill.name == "web_search":
                lines.append(f"  When to use: User asks for current information, news, research, facts")
                lines.append(f"  Result format: Search results with titles, URLs, and snippets")
            elif skill.name == "calculator":
                lines.append(f"  When to use: User asks for calculations, math problems")
                lines.append(f"  Result format: Numerical calculation result")
            elif skill.name == "location":
                lines.append(f"  When to use: User asks for location-based information")
                lines.append(f"  Result format: Location data with coordinates and details")

            lines.append("")  # Blank line between skills

        return "\n".join(lines)

    def build_prompt(
        self,
        user_message: str,
        subject: dict,
        current_object: dict,
        conversation_history: list[dict],
        use_cache: bool = True,
        skill_results: Optional[list[dict]] = None,
        is_greeting_before_skills: bool = False,
        conversation_summary: Optional[str] = None,
    ) -> list[dict]:
        """
        Build prompt with provider-specific optimizations.

        Args:
            user_message: Current user message
            subject: User's accumulated intent/preferences
            current_object: What's being discussed
            conversation_history: Previous messages (list of {"role": "...", "content": "..."})
            use_cache: Whether to use cache_control (Anthropic only)
            skill_results: Optional list of skill execution results
            is_greeting_before_skills: True if this is a greeting message before skill execution

        Returns:
            List of messages with cache_control directives if applicable
        """
        # Log parameters
        logger.info(f"\n{'='*80}")
        logger.info(f"[PROMPT_BUILDER] Building prompt...")
        logger.info(f"{'='*80}")
        logger.info(f"Provider: {self.provider}")
        logger.info(f"Use Cache: {use_cache}")
        logger.info(f"is_greeting_before_skills: {is_greeting_before_skills}")
        logger.info(f"User Message: {user_message}")
        logger.info(f"Skill Results: {len(skill_results) if skill_results else 0}")
        logger.info(f"{'='*80}\n")

        # IMPORTANT: For Anthropic, ALWAYS use cache_control format
        # - First message: Creates the cache
        # - Subsequent messages: Uses the cache (90% savings)
        # The use_cache parameter is only for logging/analytics
        if self.provider == "anthropic":
            logger.info(f"[PROMPT_BUILDER] Using Anthropic cached format (cache_control enabled)")
            messages = self._build_anthropic_cached_prompt(
                user_message, subject, current_object, conversation_history, skill_results, is_greeting_before_skills, conversation_summary
            )
        else:
            logger.info(f"[PROMPT_BUILDER] Using standard format (provider doesn't support caching)")
            messages = self._build_standard_prompt(
                user_message, subject, current_object, conversation_history, skill_results, is_greeting_before_skills, conversation_summary
            )

        # Log constructed prompt
        logger.info(f"\n{'='*80}")
        logger.info(f"[PROMPT_BUILDER] Constructed Prompt Messages:")
        logger.info(f"{'='*80}")
        logger.info(f"Total Messages: {len(messages)}")
        logger.info(f"\n{'-'*80}")
        for i, msg in enumerate(messages, 1):
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
            # Handle both string content and list content (Anthropic cache_control format)
            if isinstance(content, list):
                text_parts = [c.get("text", "") for c in content if c.get("type") == "text"]
                content_str = " ".join(text_parts)
            else:
                content_str = str(content)
            logger.info(f"\nMessage {i} - Role: [{role}]")
            logger.info(f"Content Length: {len(content_str)} chars")
            logger.info(f"FULL Content:")
            logger.info(f"{content_str}")
            logger.info(f"{'-'*80}")
        logger.info(f"{'='*80}\n")

        return messages

    def _build_anthropic_cached_prompt(
        self,
        user_message: str,
        subject: dict,
        current_object: dict,
        conversation_history: list[dict],
        skill_results: Optional[list[dict]] = None,
        is_greeting_before_skills: bool = False,
        conversation_summary: Optional[str] = None,
    ) -> list[dict]:
        """
        Build prompt with Anthropic's cache_control.

        IMPORTANT: Only cache STATIC content that is shared across ALL conversations!
        - ✅ System prompt (same for everyone)
        - ✅ Available skills (same for everyone)
        - ✅ Date/time (same for everyone on the same day)
        - ❌ Conversation summaries (unique per conversation - no cache reuse!)
        - ❌ Conversation history (unique per conversation - no cache reuse!)
        - ❌ Skill results (unique per query - no cache reuse!)

        Cache structure:
        1. System prompt (static) - CACHED (ONLY CACHE POINT)
        2. Date/Time (dynamic, daily change, shared across conversations) - NOT CACHED (too small)
        3. Subject context (small, changes often) - NOT CACHED
        4. Object context (small, changes often) - NOT CACHED
        5. Conversation summary (unique per conversation) - NOT CACHED
        6. Conversation history (unique per conversation) - NOT CACHED
        7. Skill results (query-specific) - NOT CACHED
        8. Current user message - NOT CACHED
        """
        messages = []

        # Get current datetime and available skills
        current_datetime = self._get_current_datetime()
        available_skills = self._get_available_skills()

        # 1. System prompt with cache control
        # IMPORTANT: Do NOT include date/time or dynamic content in cached content!
        # Only cache the STATIC system prompt that is the same for ALL conversations
        system_prompt_text = self.SYSTEM_PROMPT
        if available_skills:
            system_prompt_text += f"\n\n{available_skills}"

        # System prompt with cache_control (ONLY cache static content shared across ALL conversations)
        system_message = {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": system_prompt_text,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        }
        messages.append(system_message)

        # Add dynamic greeting instruction as separate uncached message if needed
        if is_greeting_before_skills:
            messages.append({
                "role": "system",
                "content": "CRITICAL INSTRUCTION: Respond with ONLY a brief 5-10 word acknowledgment. Skills will execute separately. Do NOT generate results, events, or details. Just say you'll search. Example: 'Sure! Let me find those events for you.'"
            })

        # Date/time as separate uncached message (changes daily, small, not worth caching)
        messages.append({
            "role": "system",
            "content": f"**Current Date & Time:** {current_datetime}"
        })

        # 2. Subject context (NO cache - too small, changes often)
        subject_context = self._format_subject(subject)
        if subject_context:
            messages.append({
                "role": "system",
                "content": f"**User's Intent & Preferences:**\n{subject_context}"
            })

        # 3. Object context (NO cache - too small, changes often)
        object_context = self._format_object(current_object)
        if object_context:
            messages.append({
                "role": "system",
                "content": f"**Current Focus:**\n{object_context}"
            })

        # 4. Conversation summary (if exists) - NOT CACHED
        # Summary is unique per conversation, so caching it provides NO benefit across conversations
        if conversation_summary:
            messages.append({
                "role": "system",
                "content": f"**Conversation Summary:**\n{conversation_summary}"
            })

        # 5. Conversation history - NOT CACHED
        # History is unique per conversation, so caching provides NO benefit across conversations
        # Even within a conversation, history changes every turn, so cache writes cost more than they save
        if conversation_history:
            messages.extend(conversation_history)

        # 6. Skill results (if any) - NOT CACHED (query-specific, changes every turn)
        if skill_results:
            skill_context = self._format_skill_results(skill_results)
            messages.append({
                "role": "user",
                "content": f"**Skill Execution Results:**\n{skill_context}",
            })

        # 7. Current user message - NOT CACHED (unique every turn)
        messages.append({"role": "user", "content": user_message})

        return messages

    def _build_standard_prompt(
        self,
        user_message: str,
        subject: dict,
        current_object: dict,
        conversation_history: list[dict],
        skill_results: Optional[list[dict]] = None,
        is_greeting_before_skills: bool = False,
        conversation_summary: Optional[str] = None,
    ) -> list[dict]:
        """
        Build standard prompt without caching (OpenAI/Together).

        Structure:
        1. System prompt with Subject and Object context
        2. Conversation summary (if exists)
        3. Conversation history
        4. Skill results (if any)
        5. Current user message
        """
        messages = []

        # Get current datetime and available skills
        current_datetime = self._get_current_datetime()
        available_skills = self._get_available_skills()

        # 1. System prompt with current datetime, skills, and context
        system_content = f"{self.SYSTEM_PROMPT}\n\n**Current Date & Time (for your reference only - don't mention this unless relevant):** {current_datetime}"
        if available_skills:
            system_content += f"\n\n{available_skills}"

        subject_context = self._format_subject(subject)
        if subject_context:
            system_content += f"\n\n**User's Intent & Preferences:**\n{subject_context}"

        object_context = self._format_object(current_object)
        if object_context:
            system_content += f"\n\n**Current Focus:**\n{object_context}"

        # Add special instruction for greeting-before-skills BEFORE appending to messages
        if is_greeting_before_skills:
            system_content += "\n\nCRITICAL INSTRUCTION: Respond with ONLY a brief 5-10 word acknowledgment. Skills will execute separately. Do NOT generate results, events, or details. Just say you'll search. Example: 'Sure! Let me find those events for you.'"

        messages.append({"role": "system", "content": system_content})

        # 2. Conversation summary (if exists)
        if conversation_summary:
            messages.append({
                "role": "system",
                "content": f"**Conversation Summary:**\n{conversation_summary}"
            })

        # 3. Conversation history
        messages.extend(conversation_history)

        # 4. Skill results (if any)
        if skill_results:
            skill_context = self._format_skill_results(skill_results)
            messages.append({
                "role": "user",
                "content": f"**Skill Execution Results:**\n{skill_context}",
            })

        # 5. Current user message
        messages.append({"role": "user", "content": user_message})

        return messages

    def _format_subject(self, subject: dict) -> str:
        """
        Format Subject into human-readable context.

        Subject structure:
        {
          "goals": ["find running shoes", "under $100"],
          "constraints": ["size 10", "blue color"],
          "preferences": ["Nike brand", "lightweight"]
        }
        """
        if not subject or not any(subject.get(k) for k in ["goals", "constraints", "preferences"]):
            return ""

        lines = []

        goals = subject.get("goals", [])
        if goals:
            lines.append(f"Goals: {', '.join(goals)}")

        constraints = subject.get("constraints", [])
        if constraints:
            lines.append(f"Constraints: {', '.join(constraints)}")

        preferences = subject.get("preferences", [])
        if preferences:
            lines.append(f"Preferences: {', '.join(preferences)}")

        return "\n".join(lines)

    def _format_object(self, obj: dict) -> str:
        """
        Format Object into human-readable context.

        Object structure:
        {
          "type": "product",
          "attributes": {"name": "Nike Air Max", "price": 89.99},
          "data": {...}  # Cached skill data (not shown to LLM)
        }
        """
        if not obj or not obj.get("type"):
            return ""

        lines = [f"Type: {obj['type']}"]

        attributes = obj.get("attributes", {})
        if attributes:
            attr_lines = [f"  {k}: {v}" for k, v in attributes.items()]
            lines.append("Attributes:")
            lines.extend(attr_lines)

        # Include cached data summary (not full data)
        data = obj.get("data", {})
        if data:
            data_keys = list(data.keys())
            lines.append(f"Available data: {', '.join(data_keys)}")

        return "\n".join(lines)

    def _format_skill_results(self, skill_results: list[dict]) -> str:
        """
        Format skill execution results into human-readable context.

        Skill results structure:
        [
          {
            "skill": "web_search",
            "result": {"results": [...], "query": "..."}
          },
          {
            "skill": "calculator",
            "error": "Division by zero"
          }
        ]
        """
        if not skill_results:
            return ""

        lines = []
        for result in skill_results:
            skill_name = result.get("skill", "unknown")

            if "error" in result:
                lines.append(f"❌ Skill '{skill_name}' failed: {result['error']}")
            else:
                lines.append(f"✅ Skill '{skill_name}' executed successfully:")
                result_data = result.get("result", {})

                # Format result based on type
                if isinstance(result_data, dict):
                    for key, value in result_data.items():
                        if isinstance(value, (list, dict)):
                            lines.append(f"  {key}: {json.dumps(value, indent=2)}")
                        else:
                            lines.append(f"  {key}: {value}")
                else:
                    lines.append(f"  {result_data}")

            lines.append("")  # Empty line between results

        return "\n".join(lines)

    def estimate_tokens(
        self, messages: list[dict]
    ) -> tuple[int, int]:
        """
        Estimate token counts for base input and cache reads.

        Returns:
            Tuple of (base_input_tokens, cache_read_tokens)

        Note: This is a rough estimate. Actual token counts come from LLM response.
        """
        base_tokens = 0
        cache_tokens = 0

        for msg in messages:
            content = msg.get("content", "")

            # Check if content has cache_control
            if isinstance(content, list):
                for block in content:
                    text = block.get("text", "")
                    token_count = len(text) // 4  # Rough estimate: 4 chars per token

                    if "cache_control" in block:
                        cache_tokens += token_count
                    else:
                        base_tokens += token_count
            else:
                # String content (no caching)
                base_tokens += len(content) // 4

        return base_tokens, cache_tokens
