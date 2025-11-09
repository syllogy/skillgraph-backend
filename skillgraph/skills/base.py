"""
Base Skill Class - Abstract interface for all skills

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""

from abc import ABC, abstractmethod
from typing import Any, Optional

from ..llm.base import BaseLLM


class BaseSkill(ABC):
    """
    Abstract base class for all skills.

    A skill is a self-contained capability that:
    - Knows when it's relevant to a user query (is_relevant)
    - Can execute a specific task using tools and LLM (execute)
    - Returns structured results

    Skills are the "smart" layer that understands domain logic and orchestrates
    tools (which are "dumb" utilities).
    """

    def __init__(
        self,
        name: str,
        description: str,
        render_mode: str = "llm_synthesis",
        render_type: Optional[str] = None,
        cacheable: bool = False,
        cache_ttl_minutes: int = 15,
        interactive: bool = False,
        max_turns: int = 10,
        strategy_requirement: str = "auto",
        **metadata: Any
    ):
        """
        Initialize skill with metadata.

        Args:
            name: Unique skill identifier (lowercase, underscores)
            description: What this skill does
            render_mode: How skill results are rendered
                - "llm_synthesis": LLM processes and synthesizes results
                - "direct": Skill returns structured data for frontend rendering
                - "skill_result": Skill returns structured data (for multi-turn workflows)
            render_type: Type identifier for frontend rendering (e.g., "search_results", "location_map")
                Required if render_mode="direct" or "skill_result"
            cacheable: Whether skill results can be cached across messages
            cache_ttl_minutes: How long cached results are valid (default: 15 minutes)
            interactive: Whether skill supports multi-turn workflows (skill mode)
            max_turns: Maximum turns allowed in skill mode (default: 10)
            strategy_requirement: Conversation strategy needed for this skill
                - "lightweight": Can run in lightweight mode
                - "detailed": Requires detailed mode (forces upgrade)
                - "auto": Adapts to current strategy (default)
            metadata: Additional info
                - use_cases: List of use case strings
                - example_queries: List of example query strings
                - keywords: List of keyword strings for quick matching
        """
        self.name = name
        self.description = description
        self.render_mode = render_mode
        self.render_type = render_type
        self.cacheable = cacheable
        self.cache_ttl_minutes = cache_ttl_minutes
        self.interactive = interactive
        self.max_turns = max_turns
        self.strategy_requirement = strategy_requirement
        self.use_cases = metadata.get("use_cases", [])
        self.example_queries = metadata.get("example_queries", [])
        self.keywords = metadata.get("keywords", [])

        # Validate render_mode
        if render_mode not in ["llm_synthesis", "direct", "skill_result"]:
            raise ValueError(f"Invalid render_mode: {render_mode}. Must be 'llm_synthesis', 'direct', or 'skill_result'")

        # Validate render_type for direct mode and skill_result mode
        if render_mode in ["direct", "skill_result"] and not render_type:
            raise ValueError(f"render_type is required when render_mode='{render_mode}'")

        # Embedding for semantic matching (set by router)
        self.embedding: Optional[list[float]] = None

        # Guardrails for security (applied before execution)
        self.guardrails: list[Any] = []  # Type: list[Guardrail]

    def add_guardrail(self, guardrail: Any) -> None:
        """
        Add a guardrail to this skill.

        Guardrails are security checks that run before skill execution.
        If any guardrail fails, execution is terminated.

        Args:
            guardrail: Guardrail instance
        """
        self.guardrails.append(guardrail)

    @abstractmethod
    async def is_relevant(
        self,
        query: str,
        context: dict[str, Any],
        llm: Optional[BaseLLM] = None
    ) -> tuple[bool, float]:
        """
        Determine if this skill can handle the query.

        This is a fast check to filter skills before semantic matching.
        Use keyword matching, pattern matching, or simple heuristics.
        Can optionally use LLM for complex relevance checking.

        Args:
            query: User's question/request
            context: Conversation context
                - user_id: Current user ID
                - conversation_id: Current conversation ID
                - history: Recent message history
                - ... (other context)
            llm: Optional LLM for complex relevance checking

        Returns:
            (is_relevant, confidence_score)
            - is_relevant: True if skill can handle this query
            - confidence_score: 0.0-1.0 confidence level
                - 0.9-1.0: Very confident
                - 0.7-0.9: Confident
                - 0.5-0.7: Moderate confidence
                - Below 0.5: Not confident
        """
        pass

    @abstractmethod
    async def execute(
        self,
        query: str,
        context: dict[str, Any],
        llm: BaseLLM,
        tools: dict[str, Any]  # Type: dict[str, BaseTool]
    ) -> dict[str, Any]:
        """
        Execute the skill.

        This is where the skill's intelligence lives. The skill should:
        1. Use LLM to understand the query and extract requirements
        2. Call appropriate tools to fetch/process data
        3. Return results in appropriate format based on render_mode

        Args:
            query: User's question/request
            context: Conversation context
            llm: LLM instance for reasoning and language understanding
            tools: Available tools (database, api_call, file_ops, web_search, etc.)

        Returns:
            For render_mode="llm_synthesis":
            {
                "success": bool,
                "result": Any,  # Result for LLM to synthesize
                "render_mode": "llm_synthesis",
                "metadata": dict,  # Tool calls, tokens used, etc.
                "error": Optional[str]
            }

            For render_mode="direct":
            {
                "success": bool,
                "render_mode": "direct",
                "render_type": str,  # e.g., "search_results", "location_map"
                "data": dict,  # Structured data for frontend rendering
                "cache_key": str,  # Unique key for caching (if cacheable)
                "expires_at": datetime,  # Expiration time (if cacheable)
                "metadata": dict,
                "error": Optional[str]
            }
        """
        pass

    async def _load_learnings(self, context: dict[str, Any], db_session: Any = None) -> str:
        """
        Load learnings for this skill from database.

        Learnings are improvements/tips from previous executions via Reflexion.
        Two types:
        - User-specific: Preferences for a specific user
        - User-agnostic: General improvements applicable to all users

        Args:
            context: Execution context with user_id, skill_id, etc.
            db_session: Database session (optional)

        Returns:
            Formatted string with learnings to add to skill prompt
        """
        if not db_session:
            return ""

        try:
            from sqlalchemy import select
            from ..database.models import SkillLearning

            user_id = context.get("user_id")
            if not user_id:
                return ""

            # Get skill ID from context or lookup by name
            skill_id = context.get("skill_id")
            if not skill_id:
                # Try to find skill ID by name
                from ..database.models import Skills
                result = await db_session.execute(
                    select(Skills.id).where(Skills.name == self.name)
                )
                skill_id = result.scalar()

            if not skill_id:
                return ""

            # Query learnings (user-specific + user-agnostic)
            from sqlalchemy import or_
            query = select(SkillLearning).where(
                SkillLearning.skill_id == skill_id,
                or_(
                    SkillLearning.user_id == user_id,  # User-specific
                    SkillLearning.user_id.is_(None)   # User-agnostic
                )
            ).order_by(SkillLearning.created_at.desc()).limit(10)

            result = await db_session.execute(query)
            learnings = result.scalars().all()

            if not learnings:
                return ""

            # Format learnings for prompt
            lines = ["**Learnings from Previous Executions:**"]
            for learning in learnings:
                prefix = "🔹 [User-specific]" if learning.is_user_specific else "🔸 [General]"
                lines.append(f"{prefix} {learning.learning_text}")

            return "\n".join(lines)

        except Exception as e:
            # Don't fail skill execution if learnings fail to load
            print(f"[SKILL] Warning: Failed to load learnings: {e}")
            return ""

    async def execute_with_guardrails(
        self,
        query: str,
        context: dict[str, Any],
        llm: BaseLLM,
        tools: dict[str, Any]
    ) -> dict[str, Any]:
        """
        Execute skill with guardrail checks and learnings.

        This wraps the execute() method with:
        1. Security guardrails
        2. Reflexion learnings (loaded and added to context)

        All guardrails must pass before execution proceeds.

        Args:
            query: User's question/request
            context: Conversation context
            llm: LLM instance
            tools: Available tools

        Returns:
            Result dict with success/error/result fields
        """
        # Add skill info to context for guardrails
        context["skill_name"] = self.name
        context["query"] = query

        # Load learnings from previous executions (PRD-aligned)
        db_session = context.get("db_session")
        if db_session:
            learnings = await self._load_learnings(context, db_session)
            if learnings:
                context["learnings"] = learnings
                print(f"[SKILL] Loaded learnings for {self.name}:\n{learnings}")

        # Check all guardrails
        for guardrail in self.guardrails:
            passed, error = await guardrail.check(context)

            if not passed:
                # Guardrail failed - log and terminate
                await self._log_guardrail_failure(guardrail, context, error)

                return {
                    "success": False,
                    "result": None,
                    "error": error,
                    "metadata": {
                        "terminated_by": guardrail.name,
                        "session_terminated": True
                    }
                }

        # All guardrails passed - execute skill
        try:
            return await self.execute(query, context, llm, tools)
        except Exception as e:
            # Catch any unhandled exceptions
            return {
                "success": False,
                "result": None,
                "error": f"Skill execution failed: {str(e)}",
                "metadata": {
                    "skill_name": self.name,
                    "exception_type": type(e).__name__
                }
            }

    async def _log_guardrail_failure(
        self,
        guardrail: Any,
        context: dict[str, Any],
        error: str
    ) -> None:
        """
        Log guardrail failure for security audit.

        This writes to the security_violations table for monitoring
        and compliance purposes.

        Args:
            guardrail: Failed guardrail
            context: Execution context
            error: Error message
        """
        # Import here to avoid circular dependencies
        import json
        from datetime import datetime

        # TODO: Write to database in Phase 4 when we have ConversationManager
        # For now, just log to console
        print(f"""
[SECURITY VIOLATION] {datetime.utcnow().isoformat()}
Skill: {self.name}
Guardrail: {guardrail.name}
User: {context.get('user_id')}
Error: {error}
Context: {json.dumps(context, default=str, indent=2)}
""")

    def __repr__(self) -> str:
        """String representation of skill."""
        return f"<{self.__class__.__name__}: {self.name}>"
