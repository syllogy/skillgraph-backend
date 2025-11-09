"""
Request Schemas

Pydantic models for API request validation.

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any, List, Literal
from uuid import UUID


class CreateConversationRequest(BaseModel):
    """Create a new conversation."""
    title: Optional[str] = Field(None, description="Conversation title")
    strategy: Literal["lightweight", "detailed"] = Field(
        "lightweight",
        description="Conversation strategy"
    )


class SendMessageRequest(BaseModel):
    """Send a message in a conversation."""
    message: str = Field(..., min_length=1, description="User message")
    parent_message_id: Optional[UUID] = Field(None, description="Parent message for threading")
    context: Optional[Dict[str, Any]] = Field(None, description="Additional context")


class CreateSkillRequest(BaseModel):
    """Create a custom skill."""
    name: str = Field(..., min_length=1, description="Skill name (lowercase_with_underscores)")
    description: str = Field(..., min_length=1, description="What the skill does")
    implementation_code: str = Field(..., min_length=1, description="Python implementation code")
    keywords: List[str] = Field(default_factory=list, description="Keywords for skill matching")
    use_cases: List[str] = Field(default_factory=list, description="Example use cases")
    example_queries: List[str] = Field(default_factory=list, description="Example queries")


class FeedbackRequest(BaseModel):
    """Submit user feedback."""
    conversation_id: UUID = Field(..., description="Conversation UUID")
    message_id: UUID = Field(..., description="Message UUID being rated")
    rating: int = Field(..., ge=1, le=5, description="Rating (1-5)")
    feedback_text: Optional[str] = Field(None, description="Optional feedback text")
    corrections: Optional[Dict[str, str]] = Field(None, description="Optional corrections")


class GenerateSkillRequest(BaseModel):
    """Generate a skill using LLM."""
    task_description: str = Field(..., min_length=1, description="What the skill should do")
    examples: List[Dict[str, str]] = Field(
        ...,
        description="Example queries and expected behaviors"
    )


class AnalyticsQueryRequest(BaseModel):
    """Query analytics with filters."""
    skill_id: Optional[str] = Field(None, description="Filter by skill")
    time_window_days: int = Field(30, ge=1, le=365, description="Time window in days")
    mode: Optional[Literal["analytical", "coding"]] = Field(
        None,
        description="Reflexion mode filter"
    )
