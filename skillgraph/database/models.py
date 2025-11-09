"""
Database models for skillgraph.

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""

from datetime import datetime
from typing import Optional

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship
from pgvector.sqlalchemy import Vector

Base = declarative_base()


class User(Base):
    """
    User table for authentication and access control.

    Attributes:
        id: Unique user identifier (UUID)
        email: User email address (unique)
        is_active: Whether the user account is active
        created_at: Account creation timestamp
        last_login: Last login timestamp
        extra_metadata: Additional user metadata (JSONB)
    """
    __tablename__ = "users"

    id = Column(UUID(as_uuid=True), primary_key=True)
    email = Column(String(255), unique=True, nullable=False, index=True)
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    last_login = Column(DateTime, nullable=True)
    extra_metadata = Column(JSONB, default=dict)

    # Relationships
    conversations = relationship("Conversation", foreign_keys="[Conversation.user_id]", primaryjoin="User.id==foreign(Conversation.user_id)")

    __table_args__ = (
        Index("idx_users_email", "email"),
        Index("idx_users_created", "created_at"),
    )


class OTPVerification(Base):
    """
    OTP verification table for email-based authentication.

    Attributes:
        id: Unique OTP record identifier (UUID)
        email: Email address for OTP
        otp_code: 6-digit OTP code
        is_verified: Whether OTP has been verified
        expires_at: OTP expiration timestamp (5 minutes)
        created_at: OTP creation timestamp
    """
    __tablename__ = "otp_verifications"

    id = Column(UUID(as_uuid=True), primary_key=True)
    email = Column(String(255), nullable=False, index=True)
    otp_code = Column(String(6), nullable=False)
    is_verified = Column(Boolean, default=False, nullable=False)
    expires_at = Column(DateTime, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    __table_args__ = (
        Index("idx_otp_email_created", "email", "created_at"),
    )


class TokenUsage(Base):
    """
    Token usage tracking table for monitoring LLM API costs per user.

    Attributes:
        id: Unique usage record identifier (UUID)
        user_id: User identifier
        conversation_id: Conversation identifier
        message_id: Message identifier
        provider: LLM provider (anthropic/openai/together/etc)
        model: Model name
        input_tokens: Number of input tokens
        output_tokens: Number of output tokens
        cache_creation_tokens: Tokens used for cache creation (Anthropic)
        cache_read_tokens: Tokens read from cache (Anthropic)
        total_cost: Total cost in USD
        created_at: Timestamp of usage
    """
    __tablename__ = "token_usage"

    id = Column(UUID(as_uuid=True), primary_key=True)
    user_id = Column(UUID(as_uuid=True), ForeignKey("users.id"), nullable=False, index=True)
    conversation_id = Column(UUID(as_uuid=True), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=True, index=True)
    message_id = Column(UUID(as_uuid=True), ForeignKey("messages.id", ondelete="CASCADE"), nullable=True)
    provider = Column(String(50), nullable=False)
    model = Column(String(100), nullable=False)
    input_tokens = Column(Integer, default=0)
    output_tokens = Column(Integer, default=0)
    cache_creation_tokens = Column(Integer, default=0)
    cache_read_tokens = Column(Integer, default=0)
    total_cost = Column(Float, default=0.0)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)

    __table_args__ = (
        Index("idx_token_usage_user_created", "user_id", "created_at"),
        Index("idx_token_usage_conversation", "conversation_id", "created_at"),
    )


class Conversation(Base):
    """
    Conversation table for storing conversation metadata.

    Attributes:
        id: Unique conversation identifier (UUID)
        user_id: User identifier
        title: Conversation title
        strategy: Conversation strategy (lightweight/detailed)
        mode: Conversation mode (agent/skill)
        active_skill: Name of skill controlling conversation (if in skill mode)
        skill_session_started: When skill mode started
        skill_turn_count: Number of turns in current skill session
        created_at: Timestamp of creation
        updated_at: Timestamp of last update
        extra_metadata: Additional metadata (JSONB)
    """
    __tablename__ = "conversations"

    id = Column(UUID(as_uuid=True), primary_key=True)
    user_id = Column(UUID(as_uuid=True), ForeignKey("users.id"), nullable=False, index=True)
    title = Column(Text)
    strategy = Column(String(50), default="lightweight")
    skill_cache = Column(JSONB, default=dict)  # Cache skill results across conversation

    # Skill mode fields
    mode = Column(String(20), default="agent")  # "agent" | "skill"
    active_skill = Column(String(255), nullable=True)  # Name of controlling skill
    skill_session_started = Column(DateTime, nullable=True)
    skill_turn_count = Column(Integer, default=0)

    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    extra_metadata = Column(JSONB, default=dict)

    # Relationships
    messages = relationship("Message", foreign_keys="[Message.conversation_id]", cascade="all, delete-orphan")
    summaries = relationship("ConversationSummary", back_populates="conversation", cascade="all, delete-orphan")

    __table_args__ = (
        Index("idx_conversations_user_created", "user_id", "created_at"),
    )


class Message(Base):
    """
    Unified message table with semantic search capabilities.

    Merges previous messages + message_index tables into single source of truth.

    Attributes:
        id: Unique message identifier
        conversation_id: Reference to conversation
        user_id: User identifier
        parent_message_id: Parent message for threading
        thread_index: Thread position index
        role: Message role (user/assistant)
        content: Message content
        status: Message status (processing/completed/failed)
        sender_type: Who sent the message (agent/skill/user)
        skill_name: Name of skill if sent by skill
        skill_turn: Turn number in skill workflow
        skill_state: Skill's internal state at this turn
        embedding: Vector embedding for semantic search
        keywords: Extracted keywords for search
        subjects: Extracted subjects (who/what is acting)
        objects: Extracted objects (what is being acted upon)
        intent: Message intent (analytics/inquiry/command/casual)
        message_type: Message type (question/answer/follow_up/clarification)
        created_at: Creation timestamp
        completed_at: Completion timestamp
        extra_metadata: Additional metadata
    """
    __tablename__ = "messages"

    id = Column(UUID(as_uuid=True), primary_key=True)
    conversation_id = Column(UUID(as_uuid=True), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False, index=True)
    user_id = Column(UUID(as_uuid=True), ForeignKey("users.id"), nullable=False, index=True)

    # Threading
    parent_message_id = Column(UUID(as_uuid=True), ForeignKey("messages.id"), nullable=True, index=True)
    thread_index = Column(Integer, nullable=False)

    # Content
    role = Column(String(20), nullable=False)
    content = Column(Text, nullable=False)

    # Status
    status = Column(String(20), default="completed")

    # Skill mode fields
    sender_type = Column(String(20), default="agent")  # "agent" | "skill" | "user"
    skill_name = Column(String(255), nullable=True)  # Which skill if skill mode
    skill_turn = Column(Integer, nullable=True)  # Turn number in skill workflow
    skill_state = Column(JSONB, nullable=True)  # Skill's internal state (JSON)

    # Semantic search (merged from message_index)
    embedding = Column(Vector(384), nullable=True)  # all-MiniLM-L6-v2 dimension
    keywords = Column(JSONB, default=list)  # Extracted keywords
    subjects = Column(JSONB, default=list)  # Extracted subjects
    objects = Column(JSONB, default=list)   # Extracted objects
    intent = Column(String(50), nullable=True, index=True)  # analytics/inquiry/command/casual
    message_type = Column(String(50), nullable=True)  # question/answer/follow_up/clarification

    # Message threading & linking
    request_message_id = Column(UUID(as_uuid=True), ForeignKey("messages.id"), nullable=True)  # For assistant: points to user message
    response_message_id = Column(UUID(as_uuid=True), ForeignKey("messages.id"), nullable=True)  # For user: points to assistant response

    # Subject-Object snapshots (conversation state at time of message)
    subject_snapshot = Column(JSONB, nullable=True)  # Subject state when message was created
    object_snapshot = Column(JSONB, nullable=True)   # Object state when message was created

    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)
    completed_at = Column(DateTime, nullable=True)

    # Extra metadata
    extra_metadata = Column(JSONB, default=dict)

    __table_args__ = (
        Index("idx_messages_conversation", "conversation_id"),
        Index("idx_messages_thread", "conversation_id", "thread_index"),
        Index("idx_messages_conversation_time", "conversation_id", "created_at"),
        Index("idx_messages_user_time", "user_id", "created_at"),
        Index("idx_messages_intent", "intent"),
        Index("idx_messages_embedding", "embedding", postgresql_using="ivfflat", postgresql_with={"lists": 100}),
    )


class ConversationState(Base):
    """
    Conversation state table for Subject-Object pattern.

    Attributes:
        conversation_id: Primary key, reference to conversation
        subject: User's intent, goals, constraints (JSONB)
        current_object: Current focus with data (JSONB)
        object_history: History of object transitions (JSONB array)
        data_expires_at: When cached data expires
        last_updated: Last update timestamp
        message_count: Number of messages in conversation
    """
    __tablename__ = "conversation_states"

    conversation_id = Column(UUID(as_uuid=True), ForeignKey("conversations.id", ondelete="CASCADE"), primary_key=True)
    subject = Column(JSONB, nullable=False, default=dict)
    current_object = Column(JSONB, nullable=False, default=dict)
    object_history = Column(ARRAY(JSONB), default=list)
    data_expires_at = Column(DateTime, nullable=True)
    last_updated = Column(DateTime, default=datetime.utcnow)
    message_count = Column(Integer, default=0)


class ConversationCacheState(Base):
    """
    Conversation cache state table for tracking prompt caching.

    Attributes:
        id: Unique identifier
        conversation_id: Reference to conversation
        provider: LLM provider (anthropic, openai, etc.)
        subject_hash: MD5 hash of subject state
        object_hash: MD5 hash of object state
        subject_cached: Whether subject is cached
        object_cached: Whether object is cached
        last_cached_at: Last cache timestamp
        cache_ttl_seconds: Cache TTL in seconds
        cache_hits: Number of cache hits
        cache_misses: Number of cache misses
        updated_at: Last update timestamp
    """
    __tablename__ = "conversation_cache_state"

    id = Column(UUID(as_uuid=True), primary_key=True)
    conversation_id = Column(UUID(as_uuid=True), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False)
    provider = Column(String(50), nullable=False)

    # State hashes
    subject_hash = Column(String(32), nullable=True)
    object_hash = Column(String(32), nullable=True)

    # Cache status
    subject_cached = Column(Boolean, default=False)
    object_cached = Column(Boolean, default=False)

    # Timestamps
    last_cached_at = Column(DateTime, nullable=True)
    cache_ttl_seconds = Column(Integer, default=300)

    # Performance
    cache_hits = Column(Integer, default=0)
    cache_misses = Column(Integer, default=0)

    updated_at = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        Index("uq_cache_state_conv_provider", "conversation_id", "provider", unique=True),
    )


class CacheAnalytics(Base):
    """
    Cache analytics table for tracking cache performance and cost savings.

    Attributes:
        id: Unique identifier
        conversation_id: Reference to conversation
        message_id: Reference to message
        provider: LLM provider
        input_tokens: Number of input tokens
        cache_read_tokens: Tokens read from cache
        cache_write_tokens: Tokens written to cache
        cost_without_cache_usd: Cost without caching
        cost_with_cache_usd: Cost with caching
        savings_usd: Cost savings from cache
        created_at: Creation timestamp
    """
    __tablename__ = "cache_analytics"

    id = Column(UUID(as_uuid=True), primary_key=True)
    conversation_id = Column(UUID(as_uuid=True), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False, index=True)
    message_id = Column(UUID(as_uuid=True), ForeignKey("messages.id"), nullable=True)
    provider = Column(String(50), nullable=True, index=True)

    # Cache performance
    input_tokens = Column(Integer, nullable=True)
    cache_read_tokens = Column(Integer, nullable=True)
    cache_write_tokens = Column(Integer, nullable=True)

    # Cost tracking
    from sqlalchemy import Numeric
    cost_without_cache_usd = Column(Numeric(10, 6), nullable=True)
    cost_with_cache_usd = Column(Numeric(10, 6), nullable=True)
    savings_usd = Column(Numeric(10, 6), nullable=True)

    created_at = Column(DateTime, default=datetime.utcnow)


class ObjectIndex(Base):
    """
    Object index table for universal object classification.

    Attributes:
        id: Unique identifier
        conversation_id: Reference to conversation
        message_id: Reference to message that created this object
        object_type: Type of object (product, person, location, etc.)
        object_category: Category of the object
        object_name: Name/title of the object
        attributes: Flexible attributes (JSONB)
        user_action: User action on this object
        interaction_count: Number of interactions
        last_interaction_at: Last interaction timestamp
        embedding: Vector embedding for semantic search
        keywords: Keywords for search
        search_text: Full text for search
        created_at: Creation timestamp
        expires_at: Expiration timestamp
    """
    __tablename__ = "object_index"

    id = Column(UUID(as_uuid=True), primary_key=True)
    conversation_id = Column(UUID(as_uuid=True), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False, index=True)
    message_id = Column(UUID(as_uuid=True), ForeignKey("messages.id"), nullable=True)

    # Universal object classification
    object_type = Column(String(100), nullable=False, index=True)
    object_category = Column(String(100), nullable=True)
    object_name = Column(Text, nullable=True)

    # Flexible attributes
    attributes = Column(JSONB, nullable=False)

    # User interaction
    user_action = Column(String(50), nullable=True)
    interaction_count = Column(Integer, default=1)
    last_interaction_at = Column(DateTime, default=datetime.utcnow)

    # Search capabilities (using pgvector)
    from pgvector.sqlalchemy import Vector
    embedding = Column(Vector(768), nullable=True)
    keywords = Column(JSONB, default=list)  # Using JSONB instead of ARRAY for simplicity
    search_text = Column(Text, nullable=True)

    # Metadata
    created_at = Column(DateTime, default=datetime.utcnow)
    expires_at = Column(DateTime, nullable=True)

    __table_args__ = (
        Index("idx_object_conv_type", "conversation_id", "object_type"),
    )


class ConversationSummary(Base):
    """
    Conversation summary table for storing conversation summaries.

    Attributes:
        id: Unique summary identifier
        conversation_id: Reference to conversation
        summary: Summary text
        message_count: Number of messages summarized
        created_at: Timestamp of summary creation
    """
    __tablename__ = "conversation_summaries"

    id = Column(UUID(as_uuid=True), primary_key=True)
    conversation_id = Column(UUID(as_uuid=True), ForeignKey("conversations.id"), nullable=False, index=True)
    summary = Column(Text, nullable=False)
    message_count = Column(Integer, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    # Relationships
    conversation = relationship("Conversation", back_populates="summaries")


class Skill(Base):
    """
    Skill registry table.

    Attributes:
        id: Unique skill identifier
        name: Skill name
        description: Skill description
        use_cases: List of use cases
        embedding: Vector embedding for semantic matching
        metadata: Additional skill metadata (tools, parameters, etc.)
        enabled: Whether skill is active
        created_at: Timestamp of creation
        updated_at: Timestamp of last update
    """
    __tablename__ = "skills"

    id = Column(UUID(as_uuid=True), primary_key=True)
    name = Column(String(255), nullable=False, unique=True, index=True)
    description = Column(Text, nullable=False)
    use_cases = Column(JSONB, default=list)
    embedding = Column(Vector(384))  # all-MiniLM-L6-v2 dimension
    extra_metadata = Column(JSONB, default=dict)
    enabled = Column(Boolean, default=True, index=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships
    learnings = relationship("SkillLearning", back_populates="skill", cascade="all, delete-orphan")
    executions = relationship("SkillExecution", back_populates="skill")

    __table_args__ = (
        Index("idx_skill_embedding", "embedding", postgresql_using="ivfflat", postgresql_with={"lists": 100}),
    )


class SkillLearning(Base):
    """
    Skill learning table for storing learned patterns and improvements from reflexion.

    Attributes:
        id: Unique learning identifier
        skill_id: Reference to skill
        user_id: User identifier (NULL for user-agnostic learnings applicable to all users)
        learning_type: Type of learning (pattern/improvement/failure/reflexion)
        learning_text: The actual learning/improvement text
        query_pattern: Query pattern that triggered learning
        context_pattern: Context pattern
        outcome: Learning outcome
        is_user_specific: Whether learning is specific to user (determined by utility LLM)
        confidence: Confidence score
        created_at: Timestamp of learning
        applied_count: Number of times learning was applied
        last_applied_at: Last time learning was applied
    """
    __tablename__ = "skill_learnings"

    id = Column(UUID(as_uuid=True), primary_key=True)
    skill_id = Column(UUID(as_uuid=True), ForeignKey("skills.id"), nullable=False, index=True)
    user_id = Column(String(255), nullable=True, index=True)  # NULL = user-agnostic
    learning_type = Column(String(50), nullable=False, index=True)  # reflexion/pattern/improvement/failure
    learning_text = Column(Text, nullable=False)  # The actual learning content
    query_pattern = Column(Text)
    context_pattern = Column(JSONB, default=dict)
    outcome = Column(Text, nullable=True)
    is_user_specific = Column(Boolean, default=False, index=True)
    confidence = Column(Float, default=0.5)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)
    applied_count = Column(Integer, default=0)
    last_applied_at = Column(DateTime, nullable=True)

    # Relationships
    skill = relationship("Skill", back_populates="learnings")

    __table_args__ = (
        Index("idx_learning_skill_type", "skill_id", "learning_type"),
        Index("idx_learning_skill_user", "skill_id", "user_id"),
        Index("idx_learning_user_specific", "skill_id", "is_user_specific"),
    )


class SkillExecution(Base):
    """
    Skill execution tracking for analytics.

    Attributes:
        id: Unique execution identifier
        skill_id: Reference to skill
        conversation_id: Reference to conversation
        query: User query
        success: Whether execution was successful
        duration_ms: Execution duration in milliseconds
        satisfaction_score: User satisfaction (0-1)
        timestamp: Execution timestamp
        metadata: Additional execution metadata
    """
    __tablename__ = "skill_executions"

    id = Column(UUID(as_uuid=True), primary_key=True)
    skill_id = Column(UUID(as_uuid=True), ForeignKey("skills.id"), nullable=False, index=True)
    conversation_id = Column(UUID(as_uuid=True), ForeignKey("conversations.id"), index=True)
    query = Column(Text, nullable=False)
    success = Column(Boolean, nullable=False, index=True)
    duration_ms = Column(Integer)
    satisfaction_score = Column(Float)
    timestamp = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)
    extra_metadata = Column(JSONB, default=dict)

    # Relationships
    skill = relationship("Skill", back_populates="executions")

    __table_args__ = (
        Index("idx_execution_skill_time", "skill_id", "timestamp"),
    )


class ReflexionStat(Base):
    """
    Reflexion statistics for self-improvement tracking.

    Attributes:
        id: Unique stat identifier
        skill_id: Reference to skill
        reflexion_type: Type of reflexion (validation/correction/improvement)
        original_output: Original skill output
        reflexion_output: Output after reflexion
        improvement_score: Improvement score (0-1)
        timestamp: Reflexion timestamp
        metadata: Additional reflexion metadata
    """
    __tablename__ = "reflexion_stats"

    id = Column(UUID(as_uuid=True), primary_key=True)
    skill_id = Column(UUID(as_uuid=True), ForeignKey("skills.id"), index=True)
    reflexion_type = Column(String(50), nullable=False, index=True)
    original_output = Column(Text)
    reflexion_output = Column(Text, nullable=False)
    improvement_score = Column(Float)
    timestamp = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)
    extra_metadata = Column(JSONB, default=dict)

    __table_args__ = (
        Index("idx_reflexion_skill_time", "skill_id", "timestamp"),
    )
