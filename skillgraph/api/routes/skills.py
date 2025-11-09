"""
Skill Endpoints

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""
from fastapi import APIRouter, HTTPException, Depends
from typing import List, Optional

from ..schemas.requests import CreateSkillRequest, GenerateSkillRequest
from ..schemas.responses import SkillResponse, SkillStatsResponse
from ..dependencies import get_agent, get_current_user

router = APIRouter()


@router.get("/skills", response_model=List[SkillResponse])
async def list_skills(
    category: Optional[str] = None,
    user_id: str = Depends(get_current_user),
    agent = Depends(get_agent)
):
    """
    List available skills.

    Returns all skills available to the user (built-in, community, custom).
    """
    try:
        skills = agent.skill_registry.get_all()

        skill_responses = []
        for skill_name, skill in skills.items():
            skill_responses.append(SkillResponse(
                id=skill_name,
                name=skill.name,
                description=skill.description,
                category="general",  # TODO: Add category to skills
                skill_type="builtin",  # TODO: Detect skill type
                use_cases=skill.use_cases,
                example_queries=skill.example_queries,
                keywords=skill.keywords,
                is_active=True
            ))

        # Filter by category if provided
        if category:
            skill_responses = [s for s in skill_responses if s.category == category]

        return skill_responses

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list skills: {str(e)}")


@router.post("/skills/custom", response_model=SkillResponse)
async def create_custom_skill(
    request: CreateSkillRequest,
    user_id: str = Depends(get_current_user),
    agent = Depends(get_agent)
):
    """
    Create a custom skill.

    Creates a user-defined skill with provided implementation code.
    """
    try:
        from uuid import UUID
        from ...learning.learning import AdaptiveSkill

        # Create adaptive skill
        skill = AdaptiveSkill(
            name=request.name,
            description=request.description,
            implementation_code=request.implementation_code,
            version=1,
            use_cases=request.use_cases,
            example_queries=request.example_queries,
            keywords=request.keywords
        )

        # Save to database
        await agent.learning_engine._save_skill_to_db(
            skill=skill,
            user_id=user_id,
            skill_type="custom"
        )

        # Register with skill registry
        await agent.skill_registry.register(skill)

        return SkillResponse(
            id=skill.name,
            name=skill.name,
            description=skill.description,
            category="general",
            skill_type="custom",
            use_cases=skill.use_cases,
            example_queries=skill.example_queries,
            keywords=skill.keywords,
            is_active=True
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to create skill: {str(e)}")


@router.post("/skills/generate", response_model=SkillResponse)
async def generate_skill(
    request: GenerateSkillRequest,
    user_id: str = Depends(get_current_user),
    agent = Depends(get_agent)
):
    """
    Generate a skill using LLM.

    Uses the Learning Engine to dynamically generate a skill from description and examples.
    """
    try:
        from uuid import UUID

        # Generate skill using learning engine
        skill = await agent.learning_engine.generate_adaptive_skill(
            task_description=request.task_description,
            examples=request.examples,
            user_id=user_id
        )

        return SkillResponse(
            id=skill.name,
            name=skill.name,
            description=skill.description,
            category="general",
            skill_type="custom",
            use_cases=skill.use_cases,
            example_queries=skill.example_queries,
            keywords=skill.keywords,
            is_active=True
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to generate skill: {str(e)}")


@router.get("/skills/{skill_id}/stats", response_model=SkillStatsResponse)
async def get_skill_stats(
    skill_id: str,
    user_id: str = Depends(get_current_user),
    agent = Depends(get_agent)
):
    """
    Get skill performance statistics.

    Returns execution metrics for a skill.
    """
    try:
        # Get skill from registry
        skill = agent.skill_registry.get(skill_id)

        if not skill:
            raise HTTPException(status_code=404, detail=f"Skill not found: {skill_id}")

        # Get metrics (if adaptive skill)
        from ...learning.learning import AdaptiveSkill
        if isinstance(skill, AdaptiveSkill):
            metrics = skill.get_metrics()
            return SkillStatsResponse(**metrics)
        else:
            # Return default stats for non-adaptive skills
            return SkillStatsResponse(
                skill_id=skill_id,
                total_executions=0,
                success_rate=0.0,
                avg_latency=0.0,
                avg_feedback_score=0.0
            )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get skill stats: {str(e)}")
