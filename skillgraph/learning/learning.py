"""
Skill Learning Engine - 3-layer progressive skill loading system

Layer 1: Built-in skills (shipped with system)
Layer 2: Community skills (downloaded from registry)
Layer 3: Custom skills (user-created or LLM-generated)

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""
from typing import List, Optional, Dict, Any
from uuid import UUID, uuid4
from datetime import datetime
import json
import importlib
import os

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, update, insert
from sqlalchemy.dialects.postgresql import insert as pg_insert

from ..skills.base import BaseSkill
from ..skills.registry import SkillRegistry
from ..llm.base import BaseLLM
from ..database.models import Skill as SkillModel, SkillExecution, SkillLearning


class AdaptiveSkill(BaseSkill):
    """
    A skill that learns and improves from execution feedback.

    Features:
    - Tracks success/failure metrics
    - Updates implementation based on feedback
    - Version control for rollbacks
    - Performance monitoring
    """

    def __init__(
        self,
        name: str,
        description: str,
        implementation_code: str,
        version: int = 1,
        **metadata: Any
    ):
        """
        Initialize adaptive skill.

        Args:
            name: Skill identifier
            description: What the skill does
            implementation_code: Python code for execute() method
            version: Skill version number
            metadata: Additional metadata (use_cases, examples, etc.)
        """
        super().__init__(name, description, **metadata)
        self.implementation_code = implementation_code
        self.version = version

        # Performance metrics
        self.total_executions = 0
        self.successful_executions = 0
        self.failed_executions = 0
        self.total_latency = 0.0
        self.feedback_scores = []

    @property
    def success_rate(self) -> float:
        """Calculate success rate."""
        if self.total_executions == 0:
            return 0.0
        return self.successful_executions / self.total_executions

    @property
    def avg_latency(self) -> float:
        """Calculate average latency."""
        if self.total_executions == 0:
            return 0.0
        return self.total_latency / self.total_executions

    @property
    def avg_feedback_score(self) -> float:
        """Calculate average user feedback score."""
        if not self.feedback_scores:
            return 0.0
        return sum(self.feedback_scores) / len(self.feedback_scores)

    async def is_relevant(
        self,
        query: str,
        context: Dict[str, Any],
        llm: Optional[BaseLLM] = None
    ) -> tuple[bool, float]:
        """
        Determine skill relevance using keyword matching.

        Override this method for custom relevance logic.
        """
        query_lower = query.lower()

        # Check keywords
        for keyword in self.keywords:
            if keyword.lower() in query_lower:
                return True, 0.8

        return False, 0.0

    async def execute(
        self,
        query: str,
        context: Dict[str, Any],
        llm: BaseLLM,
        tools: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Execute the skill using dynamic implementation code.

        Note: This is a simplified version. In production, you'd want:
        - Sandboxed execution environment
        - Proper error handling and timeouts
        - Security validation of code
        """
        try:
            # Track execution start
            start_time = datetime.utcnow()

            # TODO: Execute implementation_code in sandboxed environment
            # For now, return a placeholder
            result = {
                "success": True,
                "result": f"Adaptive skill '{self.name}' executed (v{self.version})",
                "metadata": {
                    "version": self.version,
                    "note": "Dynamic execution not yet implemented"
                }
            }

            # Track metrics
            self.total_executions += 1
            self.successful_executions += 1
            latency = (datetime.utcnow() - start_time).total_seconds()
            self.total_latency += latency

            return result

        except Exception as e:
            self.total_executions += 1
            self.failed_executions += 1

            return {
                "success": False,
                "error": f"Adaptive skill execution failed: {str(e)}",
                "metadata": {"version": self.version}
            }

    def record_feedback(self, score: float):
        """
        Record user feedback score (1-5).

        Args:
            score: Feedback score (1-5)
        """
        if 1 <= score <= 5:
            self.feedback_scores.append(score)

    def get_metrics(self) -> Dict[str, Any]:
        """Get skill performance metrics."""
        return {
            "name": self.name,
            "version": self.version,
            "total_executions": self.total_executions,
            "success_rate": self.success_rate,
            "avg_latency": self.avg_latency,
            "avg_feedback_score": self.avg_feedback_score,
        }


class SkillLearningEngine:
    """
    3-layer skill loading system for progressive capability building.

    Layer 1: Built-in skills (shipped with system)
    Layer 2: Community skills (downloaded from registry)
    Layer 3: Custom skills (user-created or LLM-generated)
    """

    def __init__(
        self,
        db_session: AsyncSession,
        skill_registry: SkillRegistry,
        llm: BaseLLM
    ):
        """
        Initialize skill learning engine.

        Args:
            db_session: Database session
            skill_registry: Skill registry to register new skills
            llm: LLM for skill generation and adaptation
        """
        self.db = db_session
        self.skill_registry = skill_registry
        self.llm = llm

    async def load_builtin_skills(self) -> List[BaseSkill]:
        """
        Load Layer 1: Built-in skills.

        These are skills shipped with the system in skillgraph/skills/builtin/
        """
        skills = []

        # Import built-in skills dynamically
        builtin_path = os.path.join(
            os.path.dirname(__file__),
            "..",
            "skills",
            "builtin"
        )

        if not os.path.exists(builtin_path):
            return skills

        # Scan for skill files
        for filename in os.listdir(builtin_path):
            if filename.endswith("_skill.py") and not filename.startswith("__"):
                module_name = filename[:-3]  # Remove .py

                try:
                    # Import module
                    module = importlib.import_module(
                        f"..skills.builtin.{module_name}",
                        package=__name__
                    )

                    # Find skill class (should be PascalCase version of module_name)
                    class_name = "".join(
                        word.capitalize()
                        for word in module_name.split("_")
                    )

                    if hasattr(module, class_name):
                        skill_class = getattr(module, class_name)
                        skill = skill_class()
                        skills.append(skill)

                        # Register with skill registry
                        await self.skill_registry.register(skill)

                        print(f"[SkillLearningEngine] Loaded built-in skill: {skill.name}")

                except Exception as e:
                    print(f"[SkillLearningEngine] Failed to load {module_name}: {e}")

        return skills

    async def load_community_skills(
        self,
        filters: Optional[Dict] = None
    ) -> List[BaseSkill]:
        """
        Load Layer 2: Community skills from registry.

        Args:
            filters: Optional filters (category, min_rating, etc.)

        Returns:
            List of community skills
        """
        # Query database for community skills
        stmt = select(SkillModel).where(
            SkillModel.skill_type == "community",
            SkillModel.is_active == True
        )

        # Apply filters
        if filters:
            if "category" in filters:
                stmt = stmt.where(SkillModel.category == filters["category"])
            if "min_rating" in filters:
                # TODO: Add rating filter when ratings table is implemented
                pass

        result = await self.db.execute(stmt)
        skill_records = result.scalars().all()

        skills = []
        for record in skill_records:
            try:
                # Create AdaptiveSkill from database record
                skill = AdaptiveSkill(
                    name=record.name,
                    description=record.description,
                    implementation_code=record.implementation or "",
                    version=record.version,
                    use_cases=record.use_cases or [],
                    example_queries=record.example_queries or [],
                    keywords=record.keywords or []
                )

                skills.append(skill)

                # Register with skill registry
                await self.skill_registry.register(skill)

                print(f"[SkillLearningEngine] Loaded community skill: {skill.name}")

            except Exception as e:
                print(f"[SkillLearningEngine] Failed to load community skill {record.name}: {e}")

        return skills

    async def load_custom_skills(
        self,
        user_id: UUID
    ) -> List[BaseSkill]:
        """
        Load Layer 3: User's custom skills.

        Args:
            user_id: User UUID

        Returns:
            List of custom skills for this user
        """
        # Query database for user's custom skills
        stmt = select(SkillModel).where(
            SkillModel.skill_type == "custom",
            SkillModel.created_by == user_id,
            SkillModel.is_active == True
        )

        result = await self.db.execute(stmt)
        skill_records = result.scalars().all()

        skills = []
        for record in skill_records:
            try:
                # Create AdaptiveSkill from database record
                skill = AdaptiveSkill(
                    name=record.name,
                    description=record.description,
                    implementation_code=record.implementation or "",
                    version=record.version,
                    use_cases=record.use_cases or [],
                    example_queries=record.example_queries or [],
                    keywords=record.keywords or []
                )

                skills.append(skill)

                # Register with skill registry
                await self.skill_registry.register(skill)

                print(f"[SkillLearningEngine] Loaded custom skill: {skill.name} for user {user_id}")

            except Exception as e:
                print(f"[SkillLearningEngine] Failed to load custom skill {record.name}: {e}")

        return skills

    async def generate_adaptive_skill(
        self,
        task_description: str,
        examples: List[Dict],
        user_id: Optional[UUID] = None
    ) -> AdaptiveSkill:
        """
        Generate a new skill dynamically using LLM.

        Args:
            task_description: What the skill should do
            examples: Example queries and expected behaviors
            user_id: Optional user who requested the skill

        Returns:
            AdaptiveSkill instance
        """
        # Build prompt for LLM to generate skill code
        examples_text = "\n".join([
            f"Query: {ex['query']}\nExpected: {ex['expected']}"
            for ex in examples
        ])

        generation_prompt = f"""Generate a new Python skill for this task.

Task Description: {task_description}

Examples:
{examples_text}

Generate a skill with:
1. Skill name (lowercase_with_underscores)
2. Description (one sentence)
3. Keywords (list of relevant keywords)
4. Implementation code (Python function)

Return JSON:
{{
  "name": "skill_name",
  "description": "What this skill does",
  "keywords": ["keyword1", "keyword2"],
  "use_cases": ["use case 1", "use case 2"],
  "implementation_code": "async def execute(self, query, context, llm, tools):\\n    # Implementation"
}}

Skill JSON:"""

        response = await self.llm.generate(
            messages=[{"role": "user", "content": generation_prompt}],
            temperature=0.3,
            max_tokens=1000
        )

        try:
            skill_spec = json.loads(response.content)

            # Create AdaptiveSkill
            skill = AdaptiveSkill(
                name=skill_spec["name"],
                description=skill_spec["description"],
                implementation_code=skill_spec.get("implementation_code", ""),
                version=1,
                keywords=skill_spec.get("keywords", []),
                use_cases=skill_spec.get("use_cases", [])
            )

            # Save to database
            await self._save_skill_to_db(skill, user_id=user_id, skill_type="custom")

            # Register with skill registry
            await self.skill_registry.register(skill)

            print(f"[SkillLearningEngine] Generated adaptive skill: {skill.name}")

            return skill

        except json.JSONDecodeError:
            raise ValueError(f"Failed to parse LLM response as JSON: {response.content}")

    async def learn_from_feedback(
        self,
        skill_id: str,
        execution_result: Dict,
        feedback: Dict
    ) -> None:
        """
        Update skill based on execution feedback.

        Args:
            skill_id: Skill identifier
            execution_result: Result from skill execution
            feedback: User feedback (rating, comments, corrections)
        """
        # Record learning event
        learning_record = SkillLearning(
            id=uuid4(),
            skill_id=UUID(skill_id) if isinstance(skill_id, str) else skill_id,
            execution_id=execution_result.get("execution_id"),
            feedback_type="explicit" if "rating" in feedback else "implicit",
            feedback_data=feedback,
            created_at=datetime.utcnow()
        )

        self.db.add(learning_record)
        await self.db.commit()

        # Analyze feedback and determine if skill needs update
        needs_update = await self._analyze_feedback(skill_id, feedback)

        if needs_update:
            await self._update_skill(skill_id, feedback)

    async def _save_skill_to_db(
        self,
        skill: AdaptiveSkill,
        user_id: Optional[UUID] = None,
        skill_type: str = "custom"
    ):
        """Save skill to database."""
        skill_record = SkillModel(
            id=uuid4(),
            name=skill.name,
            description=skill.description,
            category="general",
            skill_type=skill_type,
            implementation=skill.implementation_code,
            version=skill.version,
            use_cases=skill.use_cases,
            example_queries=skill.example_queries,
            keywords=skill.keywords,
            created_by=user_id,
            is_active=True,
            created_at=datetime.utcnow()
        )

        self.db.add(skill_record)
        await self.db.commit()

    async def _analyze_feedback(
        self,
        skill_id: str,
        feedback: Dict
    ) -> bool:
        """
        Analyze if feedback warrants skill update.

        Returns:
            True if skill should be updated
        """
        # Simple heuristic: update if feedback rating < 3
        if "rating" in feedback and feedback["rating"] < 3:
            return True

        # Update if execution failed
        if feedback.get("success") is False:
            return True

        return False

    async def _update_skill(
        self,
        skill_id: str,
        feedback: Dict
    ):
        """
        Update skill implementation based on feedback.

        This would use LLM to:
        1. Analyze what went wrong
        2. Generate improved implementation
        3. Create new version of skill
        """
        # TODO: Implement skill update logic
        print(f"[SkillLearningEngine] Skill {skill_id} needs update based on feedback")
        pass
