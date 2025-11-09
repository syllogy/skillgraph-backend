"""
Message Types - Structured message formats for multi-message streaming

Supports:
- Text messages (LLM-generated)
- Skill result messages (direct rendering)
- Message lifecycle (start/chunk/done)

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""
from dataclasses import dataclass, field
from typing import Optional, Any, Dict, List
from datetime import datetime


@dataclass
class MessageIntent:
    """
    Represents a single intent within a user query.

    Used by MessagePlanner to decompose queries into multiple messages.
    """
    type: str  # "greeting", "skill_task", "clarification", etc.
    content: Optional[str] = None
    complexity: str = "simple"  # simple, medium, complex
    requires_skills: List[str] = field(default_factory=list)
    render_mode: str = "llm_synthesis"  # "direct" or "llm_synthesis"
    llm_tier: str = "utility"  # utility, beta, alpha
    immediate: bool = False  # Send immediately without waiting
    wait_for_skills: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MessageStart:
    """Signal the start of a new message in the sequence."""
    type: str = "message_start"
    message_number: int = 1
    total_messages: Optional[int] = None
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())


@dataclass
class TextChunk:
    """A chunk of text content (streaming)."""
    content: str
    message_number: int = 1
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    type: str = "chunk"


@dataclass
class SkillResultMessage:
    """
    Structured skill result for direct frontend rendering.

    Frontend can render this with specialized components
    instead of LLM processing.
    """
    render_type: str  # "search_results", "location_map", "calculation", etc.
    data: Dict[str, Any]
    skill_name: str
    message_number: int = 1
    cached: bool = False
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    type: str = "skill_result"


@dataclass
class MessageDone:
    """Signal the completion of a message."""
    type: str = "message_done"
    message_number: int = 1
    total_tokens: Optional[int] = None
    llm_tier: Optional[str] = None
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())


@dataclass
class ErrorMessage:
    """Error occurred during message processing."""
    error: str
    message_number: int = 1
    recoverable: bool = False
    type: str = "error"
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())


@dataclass
class ThinkingIndicator:
    """Show thinking/processing indicator to user."""
    action: str  # "searching", "calculating", "analyzing", etc.
    message_number: int = 1
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    type: str = "thinking"


def to_sse_format(message: Any) -> str:
    """
    Convert message to SSE (Server-Sent Events) format.

    Args:
        message: Any message dataclass

    Returns:
        SSE-formatted string
    """
    import json
    from dataclasses import asdict

    data = asdict(message)
    return f"data: {json.dumps(data)}\n\n"
