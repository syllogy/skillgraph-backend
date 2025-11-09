"""
Configuration models using Pydantic V2.

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""

from typing import Dict, List, Optional, Literal
from pydantic import BaseModel, Field, field_validator


class ModelConfig(BaseModel):
    """
    Configuration for a single LLM model.

    Attributes:
        provider: LLM provider (anthropic, openai, together, deepseek, huggingface)
        model: Model identifier
        api_source: API source (direct, bedrock, azure, vertex)
        max_tokens: Maximum tokens for generation
        temperature: Sampling temperature
        supports_caching: Whether model supports prompt caching
        endpoint: Custom endpoint URL (optional)
    """

    provider: Literal["anthropic", "openai", "together", "deepseek", "huggingface"]
    model: str
    api_source: Literal["direct", "bedrock", "azure", "vertex", "local"] = "direct"
    max_tokens: int = Field(default=4096, ge=1, le=100000)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    supports_caching: bool = False
    endpoint: Optional[str] = None


class RoutingConfig(BaseModel):
    """
    Configuration for LLM routing strategy.

    Attributes:
        strategy: Routing strategy (simple, complexity_based, cost_optimized)
        complexity_mapping: Map complexity levels to model aliases
        fallbacks: Fallback model order
    """

    strategy: Literal["simple", "complexity_based", "cost_optimized"] = "complexity_based"
    complexity_mapping: dict[str, str] = Field(
        default={
            "simple": "utility",
            "medium": "beta",
            "complex": "alpha",
            "strategic": "alpha",
        }
    )
    fallbacks: list[str] = Field(default=["alpha", "beta", "gamma"])


class SkillSelectionConfig(BaseModel):
    """
    Configuration for skill selection thresholds.

    Attributes:
        high_confidence: Threshold for using semantic directly (no LLM call)
        low_confidence: Threshold below which LLM decides
        semantic_weight: Weight for semantic similarity
        keyword_weight: Weight for keyword matching
    """

    high_confidence: float = Field(default=0.60, ge=0.0, le=1.0)
    low_confidence: float = Field(default=0.25, ge=0.0, le=1.0)
    semantic_weight: float = Field(default=0.7, ge=0.0, le=1.0)
    keyword_weight: float = Field(default=0.3, ge=0.0, le=1.0)

    @field_validator("keyword_weight")
    @classmethod
    def validate_weights(cls, v: float, info) -> float:
        """Ensure semantic_weight and keyword_weight sum to 1.0."""
        if "semantic_weight" in info.data:
            semantic_weight = info.data["semantic_weight"]
            total = semantic_weight + v
            if abs(total - 1.0) > 0.01:
                raise ValueError(
                    f"semantic_weight ({semantic_weight}) and keyword_weight ({v}) must sum to 1.0"
                )
        return v


class ConversationStrategyConfig(BaseModel):
    """
    Configuration for a conversation strategy.

    Attributes:
        summarize_after: Number of messages before summarization (None = never)
        keep_recent: Number of recent messages to keep in full
    """

    summarize_after: Optional[int] = Field(default=10, ge=1)
    keep_recent: int = Field(default=5, ge=1)


class ConversationConfig(BaseModel):
    """
    Configuration for conversation management.

    Attributes:
        strategies: Strategy configurations (detailed, lightweight)
        skill_selection: Skill selection thresholds
    """

    strategies: dict[str, ConversationStrategyConfig] = Field(
        default={
            "detailed": ConversationStrategyConfig(summarize_after=10, keep_recent=5),
            "lightweight": ConversationStrategyConfig(summarize_after=None, keep_recent=5),
        }
    )
    skill_selection: SkillSelectionConfig = Field(default_factory=SkillSelectionConfig)


class CacheConfig(BaseModel):
    """
    Configuration for caching layer.

    Attributes:
        enabled: Whether caching is enabled
        provider: Cache provider (redis, memory, postgres)
        redis_url: Redis connection URL
        ttl: Default TTL in seconds
        warm_on_init: Whether to warm cache on agent initialization
    """

    enabled: bool = True
    provider: Literal["redis", "memory", "postgres"] = "redis"
    redis_url: str = "redis://localhost:6379/0"
    ttl: int = Field(default=3600, ge=1)
    warm_on_init: bool = True


class DatabaseConfig(BaseModel):
    """
    Configuration for database connection.

    Attributes:
        url: Database connection URL
        pool_size: Connection pool size
        max_overflow: Maximum overflow connections
    """

    url: str = "postgresql://skillgraph:password@localhost:5432/skillgraph"
    pool_size: int = Field(default=10, ge=1, le=100)
    max_overflow: int = Field(default=20, ge=0, le=100)


class LoggingConfig(BaseModel):
    """
    Configuration for logging.

    Attributes:
        enabled: Whether logging is enabled
        level: Log level
        format: Log format (json, text)
        file: Log file path
        log_requests: Log HTTP requests
        log_llm_calls: Log LLM calls with tokens/cost
        log_skill_executions: Log skill executions
        log_cache_operations: Log cache operations
        log_errors: Log errors with stack traces
        mask_api_keys: Mask API keys in logs
        mask_user_data: Mask user messages (PII concerns)
    """

    enabled: bool = True
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    format: Literal["json", "text"] = "json"
    file: str = "logs/skillgraph.log"
    log_requests: bool = True
    log_llm_calls: bool = True
    log_skill_executions: bool = True
    log_cache_operations: bool = True
    log_errors: bool = True
    mask_api_keys: bool = True
    mask_user_data: bool = False


class MetricsConfig(BaseModel):
    """
    Configuration for Prometheus metrics.

    Attributes:
        enabled: Whether metrics are enabled
        provider: Metrics provider
        port: Metrics endpoint port
        path: Metrics endpoint path
        track_http: Track HTTP request metrics
        track_llm: Track LLM calls, tokens, costs
        track_cache: Track cache operations and hit rates
        track_skills: Track skill executions and selections
        track_conversations: Track conversation metrics
        track_database: Track database query metrics
        track_errors: Track error counters
    """

    enabled: bool = True
    provider: Literal["prometheus"] = "prometheus"
    port: int = Field(default=9090, ge=1024, le=65535)
    path: str = "/metrics"
    track_http: bool = True
    track_llm: bool = True
    track_cache: bool = True
    track_skills: bool = True
    track_conversations: bool = True
    track_database: bool = True
    track_errors: bool = True


class TracingConfig(BaseModel):
    """
    Configuration for distributed tracing.

    Attributes:
        enabled: Whether tracing is enabled
        provider: Tracing provider
        endpoint: Tracing endpoint URL
        sample_rate: Sampling rate (0.0-1.0)
        trace_http: Trace HTTP requests
        trace_llm: Trace LLM calls
        trace_skills: Trace skill executions
        trace_database: Trace database queries
    """

    enabled: bool = False
    provider: Literal["jaeger", "zipkin", "otlp"] = "jaeger"
    endpoint: str = "http://localhost:14268"
    sample_rate: float = Field(default=0.1, ge=0.0, le=1.0)
    trace_http: bool = True
    trace_llm: bool = True
    trace_skills: bool = True
    trace_database: bool = True


class ObservabilityConfig(BaseModel):
    """
    Configuration for observability (logging, metrics, tracing).

    Attributes:
        logging: Logging configuration
        metrics: Metrics configuration
        tracing: Tracing configuration
    """

    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    metrics: MetricsConfig = Field(default_factory=MetricsConfig)
    tracing: TracingConfig = Field(default_factory=TracingConfig)


class RateLimitingConfig(BaseModel):
    """
    Configuration for rate limiting.

    Attributes:
        enabled: Whether rate limiting is enabled
        requests_per_minute: Maximum requests per minute
        requests_per_day: Maximum requests per day
        burst: Burst size
    """

    enabled: bool = True
    requests_per_minute: int = Field(default=100, ge=1)
    requests_per_day: int = Field(default=10000, ge=1)
    burst: int = Field(default=20, ge=1)


class ContentSafetyConfig(BaseModel):
    """
    Configuration for content safety and moderation.

    Attributes:
        enabled: Whether content safety is enabled
        use_openai_moderation: Use OpenAI Moderation API (free & fast)
        openai_api_key: OpenAI API key for moderation
        fail_open: If True, allow content when moderation service fails
        custom_blocklist: Optional list of keywords to block
        apply_to_all_skills: Apply content safety globally to all skills
        log_violations: Log safety violations to database
    """

    enabled: bool = True
    use_openai_moderation: bool = True
    openai_api_key: Optional[str] = None
    fail_open: bool = True
    custom_blocklist: list[str] = Field(default_factory=list)
    apply_to_all_skills: bool = True
    log_violations: bool = True


class AgentConfig(BaseModel):
    """
    Root configuration for skillgraph agent.

    Attributes:
        version: Configuration version
        models: Model configurations (alpha, beta, gamma, utility)
        routing: Routing strategy configuration
        conversation: Conversation management configuration
        cache: Cache configuration
        database: Database configuration
        observability: Observability configuration
        rate_limiting: Rate limiting configuration
        content_safety: Content safety and moderation configuration
    """

    version: str = "1.0"
    models: dict[str, ModelConfig]
    routing: RoutingConfig = Field(default_factory=RoutingConfig)
    conversation: ConversationConfig = Field(default_factory=ConversationConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)
    observability: ObservabilityConfig = Field(default_factory=ObservabilityConfig)
    rate_limiting: RateLimitingConfig = Field(default_factory=RateLimitingConfig)
    content_safety: ContentSafetyConfig = Field(default_factory=ContentSafetyConfig)

    @field_validator("models")
    @classmethod
    def validate_models(cls, v: dict[str, ModelConfig]) -> dict[str, ModelConfig]:
        """Ensure required model aliases exist."""
        required_aliases = ["alpha", "beta", "gamma", "utility"]
        missing = [alias for alias in required_aliases if alias not in v]
        if missing:
            raise ValueError(
                f"Missing required model aliases: {', '.join(missing)}"
            )
        return v
