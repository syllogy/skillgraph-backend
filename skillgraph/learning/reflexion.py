"""
Reflexion System - Two-mode self-improvement system

The Reflexion System provides self-critique and improvement in two modes:
- Analytical Mode: For strategic planning, task decomposition, problem-solving
- Coding Mode: For code review, optimization, test generation

This implements the "Reflexion" pattern with mode-specific strategies.

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""
from typing import Optional, Dict, Any, List
from uuid import UUID, uuid4
from datetime import datetime
import json
import re
import logging

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from ..llm.base import BaseLLM
# from ..database.models import ReflexionStats  # TODO: Add this model later

# Configure logger
logger = logging.getLogger(__name__)


class ReflexionSystem:
    """
    Two-mode reflexion for self-improvement:
    - Analytical Mode: Strategic planning, decomposition
    - Coding Mode: Code review, optimization, test generation
    """

    def __init__(
        self,
        db_session: AsyncSession,
        llm: BaseLLM,
        utility_llm: Optional[BaseLLM] = None,
        max_attempts: int = 3
    ):
        """
        Initialize Reflexion System.

        Args:
            db_session: Database session
            llm: Primary LLM for reflexion critique/improvement
            utility_llm: Utility LLM for decision-making (fast, cheap)
            max_attempts: Maximum reflexion attempts before giving up
        """
        self.db = db_session
        self.llm = llm  # Primary LLM for deep analysis
        self.utility_llm = utility_llm or llm  # Utility LLM for decisions
        self.max_attempts = max_attempts

    async def should_use_reflexion(
        self,
        query: str,
        initial_response: str,
        complexity: str = "moderate",
        skills_used: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Use Utility LLM to determine if reflexion is worth the cost.

        Per PRD: Reflexion is selective - only for complex queries where
        self-critique will meaningfully improve quality.

        Args:
            query: User's query
            initial_response: Initial response generated
            complexity: Query complexity (simple/moderate/complex)
            skills_used: List of skills that were used

        Returns:
            {
                "should_reflect": bool,
                "reflexion_type": "analytical" | "coding" | None,
                "reasoning": str
            }
        """
        logger.info(f"[REFLEXION] Checking if reflexion is needed")
        logger.info(f"[REFLEXION]   Query: {query[:100]}...")
        logger.info(f"[REFLEXION]   Complexity: {complexity}")
        logger.info(f"[REFLEXION]   Skills used: {skills_used}")

        # Simple heuristic: Only consider reflexion for complex queries
        if complexity == "simple":
            logger.info(f"[REFLEXION]   ✗ Skipping - query too simple")
            return {
                "should_reflect": False,
                "reflexion_type": None,
                "reasoning": "Query is too simple - reflexion not cost-effective"
            }

        # Use Utility LLM to decide
        decision_prompt = f"""Decide if self-reflexion would improve this response.

Query: {query}

Initial Response: {initial_response[:500]}{'...' if len(initial_response) > 500 else ''}

Query Complexity: {complexity}
Skills Used: {skills_used or 'none'}

Reflexion is expensive (extra LLM call). Only recommend it if:
1. Response has logical flaws or errors
2. Response misses key aspects of the question
3. Response would benefit from strategic analysis
4. This is a coding/analytical task needing review

Return JSON:
{{
  "should_reflect": true/false,
  "reflexion_type": "analytical" | "coding" | null,
  "reasoning": "Why reflexion is/isn't needed (1 sentence)"
}}

Decision:"""

        logger.info(f"[REFLEXION]   === SENDING DECISION PROMPT TO UTILITY LLM ===")
        logger.info(f"[REFLEXION]   {decision_prompt[:300]}...")
        logger.info(f"[REFLEXION]   === END DECISION PROMPT ===")

        try:
            # Use UTILITY LLM for fast, cheap decision
            response = await self.utility_llm.generate(
                messages=[{"role": "user", "content": decision_prompt}],
                temperature=0.1,  # Focused decision-making
                max_tokens=150
            )

            logger.info(f"[REFLEXION]   Raw LLM response: {response.content}")

            # Parse JSON
            content = response.content.strip()
            if content.startswith("```"):
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:]

            decision = json.loads(content.strip())

            logger.info(f"[REFLEXION]   Decision: {decision}")
            logger.info(f"[REFLEXION]   Should reflect: {decision.get('should_reflect')}")
            logger.info(f"[REFLEXION]   Type: {decision.get('reflexion_type')}")
            logger.info(f"[REFLEXION]   Reasoning: {decision.get('reasoning')}")

            return decision

        except Exception as e:
            logger.error(f"[REFLEXION]   ✗ Failed to parse decision: {e}")
            # Default: no reflexion on error
            return {
                "should_reflect": False,
                "reflexion_type": None,
                "reasoning": f"Failed to determine if reflexion needed: {e}"
            }

    async def improve_response(
        self,
        query: str,
        initial_response: str,
        reflexion_type: str = "analytical"
    ) -> Dict[str, Any]:
        """
        Apply reflexion to improve an initial response.

        Args:
            query: Original user query
            initial_response: Initial response to improve
            reflexion_type: "analytical" or "coding"

        Returns:
            {
                "improved_response": str,
                "critique": str,
                "improvements_made": List[str],
                "reflexion_useful": bool
            }
        """
        logger.info(f"[REFLEXION] Running {reflexion_type} reflexion to improve response")
        logger.info(f"[REFLEXION]   Initial response length: {len(initial_response)}")

        if reflexion_type == "coding":
            return await self._improve_code_response(query, initial_response)
        else:
            return await self._improve_analytical_response(query, initial_response)

    async def _improve_analytical_response(
        self,
        query: str,
        initial_response: str
    ) -> Dict[str, Any]:
        """Improve analytical/strategic response through self-critique."""

        critique_prompt = f"""Critique this response and suggest improvements.

Query: {query}

Response: {initial_response}

Perform critical analysis:
1. What aspects of the query are not fully addressed?
2. Are there logical flaws or missing considerations?
3. How can the response be more complete/accurate?

Return JSON:
{{
  "critique": "Critical analysis of response quality",
  "missing_aspects": ["Aspect 1", "Aspect 2", ...],
  "improvements": ["Improvement 1", "Improvement 2", ...]
}}

Critique:"""

        logger.info(f"[REFLEXION]   === SENDING CRITIQUE PROMPT ===")
        logger.info(f"[REFLEXION]   {critique_prompt[:300]}...")

        critique_response = await self.llm.generate(
            messages=[{"role": "user", "content": critique_prompt}],
            temperature=0.3,
            max_tokens=500
        )

        try:
            critique_data = json.loads(critique_response.content.strip())
        except:
            logger.error(f"[REFLEXION]   ✗ Failed to parse critique")
            return {
                "improved_response": initial_response,
                "critique": "Failed to generate critique",
                "improvements_made": [],
                "reflexion_useful": False
            }

        logger.info(f"[REFLEXION]   Critique: {critique_data.get('critique')}")
        logger.info(f"[REFLEXION]   Missing aspects: {critique_data.get('missing_aspects')}")

        # Generate improved response
        improve_prompt = f"""Improve this response based on the critique.

Query: {query}

Original Response: {initial_response}

Critique: {critique_data.get('critique')}
Missing Aspects: {critique_data.get('missing_aspects')}
Improvements Needed: {critique_data.get('improvements')}

Generate an improved, more complete response that addresses all critique points.

Improved Response:"""

        logger.info(f"[REFLEXION]   Generating improved response...")

        improved = await self.llm.generate(
            messages=[{"role": "user", "content": improve_prompt}],
            temperature=0.7,
            max_tokens=1500
        )

        logger.info(f"[REFLEXION]   ✓ Generated improved response ({len(improved.content)} chars)")

        return {
            "improved_response": improved.content,
            "critique": critique_data.get('critique', ''),
            "improvements_made": critique_data.get('improvements', []),
            "reflexion_useful": True
        }

    async def _improve_code_response(
        self,
        query: str,
        initial_response: str
    ) -> Dict[str, Any]:
        """Improve code response through code review."""
        # Similar to _improve_analytical_response but focused on code
        # For now, delegate to analytical (can be specialized later)
        return await self._improve_analytical_response(query, initial_response)

    async def analytical_reflexion(
        self,
        task: str,
        previous_attempts: List[Dict],
        errors: List[str]
    ) -> Dict:
        """
        Reflect on task approach and generate improved strategy.

        Used for:
        - Multi-step planning
        - Problem decomposition
        - Strategic thinking
        - Error analysis

        Args:
            task: The task that failed
            previous_attempts: List of previous attempt results
            errors: List of errors encountered

        Returns:
            {
                "analysis": "What went wrong",
                "insights": ["Key learnings"],
                "improved_approach": "New strategy",
                "action_plan": ["Step 1", "Step 2", ...]
            }
        """
        # Build context from previous attempts
        attempts_context = "\n\n".join([
            f"Attempt {i+1}:\nApproach: {att['approach']}\nResult: {att['result']}\nError: {att.get('error', 'N/A')}"
            for i, att in enumerate(previous_attempts)
        ])

        errors_context = "\n".join([f"- {error}" for error in errors])

        reflexion_prompt = f"""Analyze this failed task and generate an improved approach.

Task: {task}

Previous Attempts:
{attempts_context}

Errors Encountered:
{errors_context}

Perform deep reflexion:
1. What was the root cause of failure?
2. What assumptions were incorrect?
3. What was missing from the approach?
4. How should the strategy change?

Return JSON:
{{
  "analysis": "Root cause analysis (2-3 sentences)",
  "insights": ["Key learning 1", "Key learning 2", ...],
  "improved_approach": "Detailed new strategy (3-4 sentences)",
  "action_plan": ["Concrete step 1", "Concrete step 2", ...]
}}

Reflexion:"""

        response = await self.llm.generate(
            messages=[{"role": "user", "content": reflexion_prompt}],
            temperature=0.3,  # Focused, analytical
            max_tokens=800
        )

        try:
            reflexion_result = json.loads(response.content)

            # Record reflexion stats
            await self._record_reflexion_stat(
                mode="analytical",
                task=task,
                previous_attempts=len(previous_attempts),
                success=True
            )

            return reflexion_result

        except json.JSONDecodeError:
            # Fallback: return structured response from text
            return {
                "analysis": response.content[:200],
                "insights": ["Failed to parse reflexion response"],
                "improved_approach": "Retry with adjusted parameters",
                "action_plan": ["Review task requirements", "Retry execution"]
            }

    async def coding_reflexion(
        self,
        code: str,
        tests: Optional[List[str]] = None,
        errors: Optional[List[str]] = None
    ) -> Dict:
        """
        Review code and suggest improvements.

        Used for:
        - Code quality review
        - Bug detection
        - Performance optimization
        - Test generation

        Args:
            code: Code to review
            tests: Optional list of test cases
            errors: Optional list of errors from code execution

        Returns:
            {
                "code_review": "Analysis of code quality",
                "issues": [{"type": "bug|performance|style", "line": 10, "fix": "..."}],
                "improved_code": "Refactored version",
                "generated_tests": ["test_case_1", ...],
                "optimization_suggestions": [...]
            }
        """
        tests_context = ""
        if tests:
            tests_context = f"\n\nExisting Tests:\n" + "\n".join([f"- {test}" for test in tests])

        errors_context = ""
        if errors:
            errors_context = f"\n\nErrors:\n" + "\n".join([f"- {error}" for error in errors])

        review_prompt = f"""Review this code and provide detailed feedback.

Code:
```python
{code}
```
{tests_context}
{errors_context}

Perform comprehensive code review:
1. Identify bugs, performance issues, style problems
2. Suggest improvements and optimizations
3. Generate refactored version
4. Generate test cases

Return JSON:
{{
  "code_review": "Overall assessment (2-3 sentences)",
  "issues": [
    {{"type": "bug|performance|style", "line": 10, "description": "...", "fix": "..."}},
    ...
  ],
  "improved_code": "Refactored Python code",
  "generated_tests": ["def test_case_1(): ...", "def test_case_2(): ..."],
  "optimization_suggestions": ["Suggestion 1", "Suggestion 2", ...]
}}

Code Review:"""

        response = await self.llm.generate(
            messages=[{"role": "user", "content": review_prompt}],
            temperature=0.2,  # Very focused for code review
            max_tokens=1500
        )

        try:
            review_result = json.loads(response.content)

            # Record reflexion stats
            await self._record_reflexion_stat(
                mode="coding",
                task="code_review",
                previous_attempts=1,
                success=True
            )

            return review_result

        except json.JSONDecodeError:
            # Fallback
            return {
                "code_review": "Failed to parse code review",
                "issues": [],
                "improved_code": code,
                "generated_tests": [],
                "optimization_suggestions": []
            }

    async def execute_with_reflexion(
        self,
        task: str,
        executor_func,
        max_attempts: Optional[int] = None
    ) -> Dict:
        """
        Execute task with automatic reflexion on failures.

        Flow:
        1. Attempt task
        2. If failed, run reflexion
        3. Apply learnings and retry
        4. Repeat up to max_attempts

        Args:
            task: Task description
            executor_func: Async function to execute (returns dict with success/error)
            max_attempts: Max attempts (defaults to self.max_attempts)

        Returns:
            {
                "success": bool,
                "result": Any,
                "attempts": int,
                "reflexions": [reflexion_results],
                "final_error": Optional[str]
            }
        """
        max_attempts = max_attempts or self.max_attempts

        attempts = []
        reflexions = []

        for attempt_num in range(1, max_attempts + 1):
            print(f"[ReflexionSystem] Attempt {attempt_num}/{max_attempts}")

            # Execute task
            result = await executor_func()

            attempts.append({
                "attempt": attempt_num,
                "approach": result.get("approach", "default"),
                "result": result.get("result"),
                "error": result.get("error"),
                "success": result.get("success", False)
            })

            # Check success
            if result.get("success"):
                return {
                    "success": True,
                    "result": result.get("result"),
                    "attempts": attempt_num,
                    "reflexions": reflexions,
                    "final_error": None
                }

            # Task failed - run reflexion if not last attempt
            if attempt_num < max_attempts:
                print(f"[ReflexionSystem] Task failed, running reflexion...")

                # Detect mode (analytical vs coding)
                is_code_task = await self._detect_code_task(task, result)

                if is_code_task and "code" in result:
                    # Coding reflexion
                    reflexion = await self.coding_reflexion(
                        code=result["code"],
                        errors=[result.get("error", "")]
                    )
                else:
                    # Analytical reflexion
                    reflexion = await self.analytical_reflexion(
                        task=task,
                        previous_attempts=attempts,
                        errors=[att.get("error", "") for att in attempts if att.get("error")]
                    )

                reflexions.append(reflexion)

                # TODO: Update executor_func with reflexion insights
                # This would require modifying task context/approach

        # All attempts failed
        return {
            "success": False,
            "result": None,
            "attempts": max_attempts,
            "reflexions": reflexions,
            "final_error": attempts[-1].get("error", "Unknown error")
        }

    async def _detect_code_task(self, task: str, result: Dict) -> bool:
        """
        Detect if this is a coding task that needs code reflexion.

        Args:
            task: Task description
            result: Task execution result

        Returns:
            True if this is a coding task
        """
        # Check if task mentions code
        code_keywords = ["code", "function", "class", "implementation", "script", "program"]
        task_lower = task.lower()

        if any(keyword in task_lower for keyword in code_keywords):
            return True

        # Check if result contains code
        if "code" in result:
            return True

        return False

    async def _record_reflexion_stat(
        self,
        mode: str,
        task: str,
        previous_attempts: int,
        success: bool
    ):
        """Record reflexion statistics to database."""
        try:
            stat = ReflexionStats(
                id=uuid4(),
                mode=mode,
                task_type=task[:100],  # Truncate if too long
                attempts=previous_attempts + 1,
                success=success,
                created_at=datetime.utcnow()
            )

            self.db.add(stat)
            await self.db.commit()

        except Exception as e:
            print(f"[ReflexionSystem] Failed to record stat: {e}")


class ReflexionMetrics:
    """Track reflexion performance metrics."""

    def __init__(self, db_session: AsyncSession):
        self.db = db_session

    async def get_reflexion_stats(
        self,
        mode: Optional[str] = None,
        days: int = 30
    ) -> Dict[str, Any]:
        """
        Get reflexion statistics.

        Args:
            mode: Optional filter by mode ("analytical" or "coding")
            days: Time window in days

        Returns:
            Statistics dict
        """
        stmt = select(ReflexionStats)

        if mode:
            stmt = stmt.where(ReflexionStats.mode == mode)

        # Filter by date
        cutoff_date = datetime.utcnow() - datetime.timedelta(days=days)
        stmt = stmt.where(ReflexionStats.created_at >= cutoff_date)

        result = await self.db.execute(stmt)
        stats = result.scalars().all()

        if not stats:
            return {
                "total_reflexions": 0,
                "success_rate": 0.0,
                "avg_attempts": 0.0,
                "by_mode": {}
            }

        total = len(stats)
        successful = sum(1 for s in stats if s.success)
        total_attempts = sum(s.attempts for s in stats)

        # Group by mode
        by_mode = {}
        for stat in stats:
            if stat.mode not in by_mode:
                by_mode[stat.mode] = {"count": 0, "success": 0}

            by_mode[stat.mode]["count"] += 1
            if stat.success:
                by_mode[stat.mode]["success"] += 1

        # Calculate per-mode stats
        for mode_name, mode_stats in by_mode.items():
            mode_stats["success_rate"] = (
                mode_stats["success"] / mode_stats["count"]
                if mode_stats["count"] > 0
                else 0.0
            )

        return {
            "total_reflexions": total,
            "success_rate": successful / total if total > 0 else 0.0,
            "avg_attempts": total_attempts / total if total > 0 else 0.0,
            "by_mode": by_mode
        }

    async def store_learning(
        self,
        skill_id: UUID,
        user_id: str,
        learning_text: str,
        context: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Store reflexion learning with utility LLM classification.

        Classifies learning as user-specific or user-agnostic, then stores.

        Args:
            skill_id: Skill that generated this learning
            user_id: User identifier
            learning_text: The actual learning/improvement text
            context: Optional context about the learning
        """
        from ..database.models import SkillLearning

        logger.info(f"[REFLEXION] Storing learning for skill {skill_id}")
        logger.info(f"[REFLEXION]   Learning: {learning_text[:100]}...")

        # Use utility LLM to classify
        classify_prompt = f"""Is this skill improvement specific to this user, or applicable to all users?

Learning: "{learning_text}"

User-specific examples:
- "User prefers metric units over imperial"
- "User works in healthcare industry"
- "User likes concise responses"

User-agnostic examples:
- "Always validate dates before processing"
- "Include error handling for API calls"
- "Provide examples when explaining concepts"

Return ONLY valid JSON:
{{
  "is_user_specific": true/false,
  "reasoning": "brief explanation"
}}"""

        try:
            response = await self.utility_llm.generate(
                messages=[{"role": "user", "content": classify_prompt}],
                temperature=0.1,
                max_tokens=200
            )

            # Parse response
            content = response.content.strip()
            # Handle markdown code blocks
            if content.startswith("```"):
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:]

            # Extract JSON
            first_brace = content.find('{')
            last_brace = content.rfind('}')
            if first_brace != -1 and last_brace != -1:
                content = content[first_brace:last_brace+1]

            result = json.loads(content)
            is_user_specific = result.get("is_user_specific", False)
            reasoning = result.get("reasoning", "")

            logger.info(f"[REFLEXION]   ✓ Classified as: {'USER-SPECIFIC' if is_user_specific else 'USER-AGNOSTIC'}")
            logger.info(f"[REFLEXION]   Reasoning: {reasoning}")

        except Exception as e:
            logger.error(f"[REFLEXION]   ✗ Classification failed: {e}")
            # Default to user-specific to be safe
            is_user_specific = True
            logger.warning(f"[REFLEXION]   Defaulting to user-specific")

        # Store in database
        learning = SkillLearning(
            id=uuid4(),
            skill_id=skill_id,
            user_id=user_id if is_user_specific else None,
            learning_type="reflexion",
            learning_text=learning_text,
            is_user_specific=is_user_specific,
            confidence=1.0,
            created_at=datetime.utcnow(),
        )

        self.db.add(learning)
        await self.db.commit()

        logger.info(f"[REFLEXION]   ✓ Learning stored in database")
