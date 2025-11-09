"""
Hybrid Skill Router - 3-tier routing with multi-skill composition and vector embeddings

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""

import json
import logging
from typing import Any, Optional, List, Tuple

from .base import BaseSkill
from .composite import DynamicCompositeSkill
from .registry import SkillRegistry
from ..llm.base import BaseLLM

# Configure logger
logger = logging.getLogger(__name__)

try:
    from sentence_transformers import SentenceTransformer
    import numpy as np
    EMBEDDINGS_AVAILABLE = True
except ImportError:
    EMBEDDINGS_AVAILABLE = False
    logger.warning("[SKILL_ROUTER] sentence-transformers not available, using keyword-based routing")


class HybridSkillRouter:
    """
    Intelligent skill routing with 3-tier strategy.

    Tier 1 (0-25% similarity): LLM decides which skill(s) to use
    Tier 2 (25-60% similarity): LLM validates or overrides matched skill
    Tier 3 (60%+ similarity): Use semantic match directly (fast path)

    Also handles multi-skill queries by creating dynamic composites.
    """

    def __init__(
        self,
        skill_registry: SkillRegistry,
        llm: BaseLLM,
        embedding_model_name: str = "all-MiniLM-L6-v2"
    ):
        """
        Initialize router with vector embeddings.

        Args:
            skill_registry: Registry containing all skills
            llm: LLM for validation and decision-making
            embedding_model_name: SentenceTransformer model name
        """
        self.registry = skill_registry
        self.llm = llm

        # Initialize embedding model
        self.embedding_model = None
        self.skill_embeddings = {}  # Cache: {skill_name: embedding_vector}

        if EMBEDDINGS_AVAILABLE:
            try:
                logger.info(f"[SKILL_ROUTER] Loading embedding model: {embedding_model_name}")
                self.embedding_model = SentenceTransformer(embedding_model_name)
                logger.info(f"[SKILL_ROUTER]   ✓ Embedding model loaded")

                # Pre-compute skill embeddings
                self._precompute_skill_embeddings()
            except Exception as e:
                logger.error(f"[SKILL_ROUTER]   ✗ Failed to load embedding model: {e}")
                self.embedding_model = None

    async def route(
        self,
        query: str,
        context: dict[str, Any]
    ) -> Optional[BaseSkill | list[BaseSkill]]:
        """
        Route query to best skill(s).

        Returns:
            - Single skill if only one needed
            - List of skills if multi-skill query
            - None if no suitable skill found

        Args:
            query: User's question/request
            context: Conversation context
        """
        logger.info(f"[SKILL_ROUTER] Routing query: {query[:100]}{'...' if len(query) > 100 else ''}")
        logger.info(f"[SKILL_ROUTER] Context keys: {list(context.keys())}")

        # Step 1: Get semantic similarities
        # TODO: Implement proper vector embeddings in Phase 5
        # For now, use quick keyword-based scoring
        logger.info(f"[SKILL_ROUTER] Step 1: Computing similarities")
        similarities = await self._compute_similarities(query, context)
        logger.info(f"[SKILL_ROUTER]   Found {len(similarities) if similarities else 0} potential matches")

        if not similarities:
            logger.info(f"[SKILL_ROUTER]   No skills matched, returning None")
            return None

        # Sort by score
        similarities.sort(key=lambda x: x[1], reverse=True)

        p0_skill, p0_score = similarities[0]

        logger.info(f"[SKILL_ROUTER] Top match: {p0_skill.name} (score: {p0_score:.2f})")

        # Step 2: Route based on confidence tier
        if p0_score >= 0.60:
            # TIER 3: High confidence - use semantic match directly
            logger.info(f"[SKILL_ROUTER] Using TIER 3 (High confidence >= 0.60)")
            logger.info(f"[SKILL_ROUTER]   Selected: {p0_skill.name}")

            selected_skills = [p0_skill]

            # Check for multi-skill requirement (within 10% of P0)
            threshold = p0_score - 0.10
            logger.info(f"[SKILL_ROUTER]   Checking for related skills (threshold: {threshold:.2f})")
            for skill, score in similarities[1:5]:  # Check top 5
                if score >= threshold:
                    logger.info(f"[SKILL_ROUTER]   Adding related skill: {skill.name} (score: {score:.2f})")
                    selected_skills.append(skill)
                else:
                    break

            if len(selected_skills) > 1:
                # Create dynamic composite
                logger.info(f"[SKILL_ROUTER]   Creating dynamic composite with {len(selected_skills)} skills")
                return DynamicCompositeSkill(selected_skills, query)
            else:
                # Return as list for consistency
                logger.info(f"[SKILL_ROUTER]   Returning single skill as list: [{selected_skills[0].name}]")
                return [selected_skills[0]]

        elif p0_score >= 0.25:
            # TIER 2: Medium confidence - LLM validates or overrides
            print(f"[Router] Tier 2: Medium confidence, LLM validating...")

            result = await self._llm_validate_or_override(
                query, p0_skill, similarities[:5], context
            )

            if result["confirmed"]:
                # LLM confirmed P0 skill
                selected_skills = [p0_skill]

                # Check if LLM suggested additional skills
                if result.get("additional_skills"):
                    selected_skills.extend(result["additional_skills"])

                if len(selected_skills) > 1:
                    return DynamicCompositeSkill(selected_skills, query)
                else:
                    return selected_skills[0]
            else:
                # LLM overrode with different skill(s)
                override_skills = result.get("override_skills", [])
                if len(override_skills) > 1:
                    return DynamicCompositeSkill(override_skills, query)
                elif override_skills:
                    return override_skills[0]
                else:
                    return None

        else:
            # TIER 1: Low confidence - LLM decides from scratch
            print(f"[Router] Tier 1: Low confidence ({p0_score:.2f}), LLM deciding...")

            selected_skills = await self._llm_select_skills(query, context)

            if len(selected_skills) > 1:
                return DynamicCompositeSkill(selected_skills, query)
            elif selected_skills:
                return selected_skills[0]
            else:
                return None

    def _precompute_skill_embeddings(self):
        """Pre-compute and cache embeddings for all skills."""
        if not self.embedding_model:
            return

        logger.info(f"[SKILL_ROUTER] Pre-computing skill embeddings...")

        for skill in self.registry.get_all():
            # Combine skill name, description, and use cases for embedding
            skill_text = f"{skill.name}: {skill.description}"

            # Add use cases if available
            if hasattr(skill, 'use_cases') and skill.use_cases:
                use_cases_str = " ".join(skill.use_cases[:3])  # Top 3 use cases
                skill_text += f" Use cases: {use_cases_str}"

            try:
                embedding = self.embedding_model.encode(skill_text, convert_to_numpy=True)
                self.skill_embeddings[skill.name] = embedding
            except Exception as e:
                logger.error(f"[SKILL_ROUTER]   ✗ Failed to embed skill {skill.name}: {e}")

        logger.info(f"[SKILL_ROUTER]   ✓ Pre-computed {len(self.skill_embeddings)} skill embeddings")

    def _cosine_similarity(self, vec1, vec2) -> float:
        """Compute cosine similarity between two vectors."""
        if EMBEDDINGS_AVAILABLE:
            return float(np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2)))
        return 0.0

    async def _compute_similarities(
        self,
        query: str,
        context: dict[str, Any]
    ) -> list[tuple[BaseSkill, float]]:
        """
        Compute similarity scores using vector embeddings (with keyword fallback).

        Args:
            query: User's query
            context: Conversation context

        Returns:
            List of (skill, score) tuples
        """
        similarities = []

        # If embeddings available, use vector similarity
        if self.embedding_model and self.skill_embeddings:
            logger.info(f"[SKILL_ROUTER]   Using vector embeddings for semantic matching")

            try:
                # Generate query embedding
                query_embedding = self.embedding_model.encode(query, convert_to_numpy=True)

                # Compute cosine similarity with each skill
                for skill in self.registry.get_all():
                    if skill.name in self.skill_embeddings:
                        skill_embedding = self.skill_embeddings[skill.name]
                        similarity = self._cosine_similarity(query_embedding, skill_embedding)

                        # Only include if similarity is above threshold
                        if similarity > 0.20:  # Minimum relevance threshold
                            similarities.append((skill, float(similarity)))

                logger.info(f"[SKILL_ROUTER]     Vector matching found {len(similarities)} candidates")
                return similarities

            except Exception as e:
                logger.error(f"[SKILL_ROUTER]   ✗ Vector similarity failed: {e}, falling back to keyword")

        # Fallback to keyword-based (original method)
        logger.info(f"[SKILL_ROUTER]   Using keyword-based matching (fallback)")
        for skill in self.registry.get_all():
            # Use skill's is_relevant method for scoring
            is_relevant, confidence = await skill.is_relevant(
                query, context, None  # No LLM for quick check
            )

            if is_relevant:
                similarities.append((skill, confidence))

        return similarities

    async def _llm_validate_or_override(
        self,
        query: str,
        p0_skill: BaseSkill,
        top_candidates: list[tuple[BaseSkill, float]],
        context: dict[str, Any]
    ) -> dict[str, Any]:
        """
        Let LLM validate or override the matched skill.

        Args:
            query: User's query
            p0_skill: Top matched skill
            top_candidates: Top 5 candidate skills
            context: Conversation context

        Returns:
            {
                "confirmed": bool,
                "override_skills": list[BaseSkill],
                "additional_skills": list[BaseSkill],
                "reasoning": str
            }
        """
        # Format candidates
        candidates_text = f"Top matched: {p0_skill.name} - {p0_skill.description}\n\n"
        candidates_text += "Other options:\n"
        for skill, score in top_candidates[1:]:
            candidates_text += f"- {skill.name} ({score:.2f}): {skill.description}\n"

        prompt = f"""
You are routing this query to the best skill(s).

Query: "{query}"

{candidates_text}

Questions:
1. Is the top matched skill correct for this query?
2. Does this query require multiple skills?

Respond in JSON:
{{
    "confirmed": true/false,
    "override_skills": ["skill1", "skill2"],
    "additional_skills": ["skill2"],
    "reasoning": "explanation"
}}

- If confirmed=true and query needs multiple skills, list them in additional_skills
- If confirmed=false, list correct skill(s) in override_skills
- Keep reasoning brief (1-2 sentences)

Response:"""

        try:
            response = await self.llm.generate(
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=300
            )

            result = json.loads(response.content)

            # Map skill names to skill objects
            if not result.get("confirmed", False):
                result["override_skills"] = [
                    self.registry.get(name)
                    for name in result.get("override_skills", [])
                    if self.registry.get(name)
                ]

            if result.get("additional_skills"):
                result["additional_skills"] = [
                    self.registry.get(name)
                    for name in result["additional_skills"]
                    if self.registry.get(name)
                ]

            return result

        except Exception as e:
            print(f"[Router] LLM validation failed: {e}")
            # Fallback: confirm P0 skill
            return {"confirmed": True}

    async def _llm_select_skills(
        self,
        query: str,
        context: dict[str, Any]
    ) -> list[BaseSkill]:
        """
        Let LLM decide which skill(s) to use from scratch.

        Args:
            query: User's query
            context: Conversation context

        Returns:
            List of selected skills
        """
        # Format all available skills
        all_skills = self.registry.get_all()
        skills_text = "\n".join([
            f"- {skill.name}: {skill.description}"
            for skill in all_skills
        ])

        prompt = f"""
You are selecting the best skill(s) for this query.

Query: "{query}"

Available skills:
{skills_text}

Select the skill(s) needed to answer this query. You can select multiple skills if needed.

Respond in JSON:
{{
    "selected_skills": ["skill1", "skill2"],
    "reasoning": "brief explanation"
}}

Response:"""

        try:
            response = await self.llm.generate(
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=200
            )

            result = json.loads(response.content)

            # Map skill names to skill objects
            selected_skills = [
                self.registry.get(name)
                for name in result.get("selected_skills", [])
                if self.registry.get(name)
            ]

            return selected_skills

        except Exception as e:
            print(f"[Router] LLM selection failed: {e}")
            return []

    def __repr__(self) -> str:
        """String representation of router."""
        return f"<HybridSkillRouter: {len(self.registry)} skills available>"
