"""
Response Schemas

Pydantic models for API responses.

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any, List
from uuid import UUID
from datetime import datetime


class ConversationResponse(BaseModel):
    """Conversation metadata."""
    id: UUID
    user_id: str
    title: str
    strategy: str
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True


class MessageResponse(BaseModel):
    """Message data."""
    id: UUID
    conversation_id: UUID
    role: str
    content: str
    status: str
    created_at: datetime
    completed_at: Optional[datetime] = None
    extra_metadata: Optional[dict] = None

    class Config:
        from_attributes = True


class ChatResponse(BaseModel):
    """Chat response with metadata."""
    conversation_id: str
    message_id: str
    response: str
    skills_used: List[str] = Field(default_factory=list)
    subject: Optional[Dict[str, Any]] = None
    object: Optional[Dict[str, Any]] = None
    cache_hit: bool = False
    tokens: Optional[Dict[str, int]] = None


class SkillResponse(BaseModel):
    """Skill metadata."""
    id: str
    name: str
    description: str
    category: str
    skill_type: str
    use_cases: List[str] = Field(default_factory=list)
    example_queries: List[str] = Field(default_factory=list)
    keywords: List[str] = Field(default_factory=list)
    is_active: bool = True


class SkillStatsResponse(BaseModel):
    """Skill performance statistics."""
    skill_id: str
    total_executions: int
    success_rate: float
    avg_latency: float
    avg_feedback_score: float


class FeedbackResponse(BaseModel):
    """Feedback submission response."""
    id: UUID
    conversation_id: UUID
    message_id: UUID
    rating: int
    created_at: datetime

    class Config:
        from_attributes = True


class FeedbackAnalyticsResponse(BaseModel):
    """Feedback analytics."""
    skill_id: Optional[str] = None
    time_window_days: int
    total_feedbacks: int
    avg_rating: float
    success_rate: float
    common_errors: List[tuple] = Field(default_factory=list)
    user_satisfaction_trend: str


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    timestamp: datetime
    version: str
    services: Dict[str, str] = Field(default_factory=dict)


class ErrorResponse(BaseModel):
    """Error response."""
    error: Dict[str, Any]

    class Config:
        json_schema_extra = {
            "example": {
                "error": {
                    "code": 400,
                    "message": "Invalid request",
                    "timestamp": "2025-01-29T10:00:00"
                }
            }
        }
