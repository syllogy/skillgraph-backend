"""
Feedback Endpoints

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""
from fastapi import APIRouter, HTTPException, Depends
from uuid import UUID

from ..schemas.requests import FeedbackRequest, AnalyticsQueryRequest
from ..schemas.responses import FeedbackResponse, FeedbackAnalyticsResponse
from ..dependencies import get_agent, get_current_user

router = APIRouter()


@router.post("/feedback", response_model=FeedbackResponse)
async def submit_feedback(
    request: FeedbackRequest,
    user_id: str = Depends(get_current_user),
    agent = Depends(get_agent)
):
    """
    Submit user feedback.

    Collects explicit feedback (rating, text, corrections) for a message.
    """
    try:
        feedback_id = await agent.feedback_manager.collect_explicit_feedback(
            conversation_id=request.conversation_id,
            message_id=request.message_id,
            user_id=user_id,
            rating=request.rating,
            feedback_text=request.feedback_text,
            corrections=request.corrections
        )

        # Get feedback record from database
        from ...database.models import Feedback
        from sqlalchemy import select

        stmt = select(Feedback).where(Feedback.id == feedback_id)
        result = await agent.db_session.execute(stmt)
        feedback = result.scalar_one()

        return FeedbackResponse(
            id=feedback.id,
            conversation_id=feedback.conversation_id,
            message_id=feedback.message_id,
            rating=feedback.rating,
            created_at=feedback.created_at
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to submit feedback: {str(e)}")


@router.post("/feedback/analytics", response_model=FeedbackAnalyticsResponse)
async def get_feedback_analytics(
    request: AnalyticsQueryRequest,
    user_id: str = Depends(get_current_user),
    agent = Depends(get_agent)
):
    """
    Get feedback analytics.

    Returns aggregated feedback metrics for skills.
    """
    try:
        if request.skill_id:
            # Get analytics for specific skill
            analytics = await agent.feedback_manager.analyze_feedback_trends(
                skill_id=request.skill_id,
                time_window_days=request.time_window_days
            )

            return FeedbackAnalyticsResponse(**analytics)
        else:
            # Return overall analytics
            # TODO: Implement global analytics
            return FeedbackAnalyticsResponse(
                skill_id=None,
                time_window_days=request.time_window_days,
                total_feedbacks=0,
                avg_rating=0.0,
                success_rate=0.0,
                common_errors=[],
                user_satisfaction_trend="stable"
            )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get analytics: {str(e)}")


@router.get("/feedback/suggestions/{skill_id}")
async def get_improvement_suggestions(
    skill_id: str,
    user_id: str = Depends(get_current_user),
    agent = Depends(get_agent)
):
    """
    Get improvement suggestions for a skill.

    Returns AI-generated suggestions based on feedback analysis.
    """
    try:
        suggestions = await agent.feedback_manager.get_improvement_suggestions(
            skill_id=skill_id
        )

        return {
            "skill_id": skill_id,
            "suggestions": suggestions
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get suggestions: {str(e)}")
