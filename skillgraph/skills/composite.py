"""
Composite Skill Class - Multi-phase skill execution

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""

from abc import abstractmethod
from typing import Any

from .base import BaseSkill
from ..llm.base import BaseLLM


class Phase:
    """
    A single phase in a composite skill.

    Phases execute sequentially, each building on previous phase results.
    """

    def __init__(self, name: str, description: str):
        """
        Initialize phase.

        Args:
            name: Phase identifier
            description: What this phase does
        """
        self.name = name
        self.description = description

    async def execute(
        self,
        query: str,
        context: dict[str, Any],
        llm: BaseLLM,
        tools: dict[str, Any],
        previous_results: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """
        Execute this phase.

        Args:
            query: Original user query
            context: Conversation context
            llm: LLM instance for reasoning
            tools: Available tools
            previous_results: Results from previous phases

        Returns:
            {
                "success": bool,
                "result": Any,
                "metadata": dict,
                "error": Optional[str]
            }
        """
        raise NotImplementedError(f"Phase {self.name} must implement execute()")


class CompositeSkill(BaseSkill):
    """
    Multi-phase skill for complex tasks.

    Composite skills break complex tasks into sequential phases:
    - Each phase has a specific subtask
    - Phases execute in order
    - Later phases can use earlier results
    - Final synthesis combines all results

    Example: MarketResearchSkill
    - Phase 1: Research market landscape
    - Phase 2: Analyze competitors
    - Phase 3: Identify target locations
    - Synthesis: Combine into strategy
    """

    def __init__(
        self,
        name: str,
        description: str,
        **metadata: Any
    ):
        """
        Initialize composite skill.

        Args:
            name: Skill identifier
            description: What this skill does
            metadata: Additional metadata (use_cases, example_queries, keywords)
        """
        super().__init__(name, description, **metadata)

        # Phases to execute (set by subclass)
        self.phases: list[Phase] = []

    async def is_relevant(
        self,
        query: str,
        context: dict[str, Any],
        llm: BaseLLM | None = None
    ) -> tuple[bool, float]:
        """
        Default relevance checking using keywords.

        Subclasses can override for custom logic.

        Args:
            query: User's query
            context: Conversation context
            llm: Optional LLM for complex checking

        Returns:
            (is_relevant, confidence_score)
        """
        query_lower = query.lower()

        # Check if any keyword matches
        if any(keyword in query_lower for keyword in self.keywords):
            return True, 0.80

        return False, 0.0

    async def execute(
        self,
        query: str,
        context: dict[str, Any],
        llm: BaseLLM,
        tools: dict[str, Any]
    ) -> dict[str, Any]:
        """
        Execute all phases sequentially.

        This is the default implementation. Subclasses can override
        for custom execution logic (e.g., parallel phases).

        Args:
            query: User's query
            context: Conversation context
            llm: LLM instance
            tools: Available tools

        Returns:
            Result dict with success/error/result fields
        """
        if not self.phases:
            return {
                "success": False,
                "error": f"Composite skill {self.name} has no phases defined"
            }

        phase_results: list[dict[str, Any]] = []
        accumulated_context = context.copy()

        # Execute each phase
        for i, phase in enumerate(self.phases):
            print(f"[{self.name}] Executing Phase {i+1}/{len(self.phases)}: {phase.name}")

            # Execute phase
            phase_result = await phase.execute(
                query=query,
                context=accumulated_context,
                llm=llm,
                tools=tools,
                previous_results=phase_results
            )

            if not phase_result["success"]:
                # Phase failed
                return {
                    "success": False,
                    "result": None,
                    "error": f"Phase {i+1} ({phase.name}) failed: {phase_result.get('error')}",
                    "metadata": {
                        "failed_phase": phase.name,
                        "phase_number": i + 1,
                        "completed_phases": phase_results
                    }
                }

            # Phase succeeded
            phase_results.append({
                "phase": phase.name,
                "result": phase_result["result"],
                "metadata": phase_result.get("metadata", {})
            })

            # Add phase result to context for next phase
            accumulated_context[f"phase_{i+1}_result"] = phase_result["result"]

        # All phases complete - synthesize results
        print(f"[{self.name}] Synthesizing {len(phase_results)} phase results")

        final_result = await self._synthesize(query, phase_results, llm)

        return {
            "success": True,
            "result": final_result,
            "metadata": {
                "skill_type": "composite",
                "phases_completed": len(phase_results),
                "phase_results": phase_results
            }
        }

    @abstractmethod
    async def _synthesize(
        self,
        query: str,
        phase_results: list[dict[str, Any]],
        llm: BaseLLM
    ) -> str:
        """
        Synthesize all phase results into final answer.

        This is called after all phases complete successfully.
        Subclasses must implement this to combine phase results.

        Args:
            query: Original user query
            phase_results: Results from all phases
            llm: LLM instance for synthesis

        Returns:
            Final synthesized result (usually a string response)
        """
        pass


class DynamicCompositeSkill(CompositeSkill):
    """
    Dynamically created composite skill for multi-skill queries.

    When a query requires multiple skills (e.g., "What's the weather
    in Tokyo and is it a good time to visit?"), the router creates
    a DynamicCompositeSkill to execute them in sequence.
    """

    def __init__(self, skills: list[BaseSkill], query: str):
        """
        Initialize dynamic composite skill.

        Args:
            skills: Skills to execute
            query: Original query that requires multiple skills
        """
        super().__init__(
            name="dynamic_composite",
            description=f"Multi-skill execution for: {query[:100]}..."
        )

        self.skills = skills
        self.original_query = query

        # Create phases from skills
        self.phases = [SkillPhase(skill) for skill in skills]

    async def _synthesize(
        self,
        query: str,
        phase_results: list[dict[str, Any]],
        llm: BaseLLM
    ) -> str:
        """
        Synthesize results from multiple skills into coherent response.

        Args:
            query: Original query
            phase_results: Results from each skill
            llm: LLM instance

        Returns:
            Combined response
        """
        import json

        synthesis_prompt = f"""
Combine these skill results into a single, coherent response.

User Query: "{query}"

Results from each skill:
{json.dumps(phase_results, indent=2, default=str)}

Provide a natural, conversational response that addresses all aspects of the query.
Make sure the response flows well and connects the different pieces of information.
"""

        response = await llm.generate(
            messages=[{"role": "user", "content": synthesis_prompt}],
            temperature=0.7,
            max_tokens=1000
        )

        return response.content


class SkillPhase(Phase):
    """
    Phase wrapper for a skill in a dynamic composite.

    This allows individual skills to be executed as phases
    within a composite skill.
    """

    def __init__(self, skill: BaseSkill):
        """
        Initialize skill phase.

        Args:
            skill: The skill to execute as a phase
        """
        super().__init__(
            name=skill.name,
            description=skill.description
        )
        self.skill = skill

    async def execute(
        self,
        query: str,
        context: dict[str, Any],
        llm: BaseLLM,
        tools: dict[str, Any],
        previous_results: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """
        Execute the wrapped skill.

        Args:
            query: Original query
            context: Conversation context
            llm: LLM instance
            tools: Available tools
            previous_results: Results from previous phases

        Returns:
            Skill execution result
        """
        # Add previous results to context
        context["previous_skill_results"] = previous_results

        # Execute the skill
        return await self.skill.execute(query, context, llm, tools)
