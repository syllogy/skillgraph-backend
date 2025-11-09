"""
Configuration validation utilities.

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""

from .models import AgentConfig


class ConfigValidator:
    """
    Validates agent configuration for common issues and best practices.
    """

    def validate(self, config: AgentConfig) -> tuple[bool, list[str]]:
        """
        Validate configuration and return warnings.

        Args:
            config: Agent configuration to validate

        Returns:
            Tuple of (is_valid, warnings_list)
        """
        warnings = []

        warnings.extend(self._validate_models(config))
        warnings.extend(self._validate_routing(config))
        warnings.extend(self._validate_conversation(config))
        warnings.extend(self._validate_observability(config))

        is_valid = len(warnings) == 0

        return is_valid, warnings

    def _validate_models(self, config: AgentConfig) -> list[str]:
        """Validate model configurations."""
        warnings = []

        for alias, model_config in config.models.items():
            if model_config.supports_caching and model_config.provider != "anthropic":
                warnings.append(
                    f"Model '{alias}' has supports_caching=True but provider is '{model_config.provider}'. "
                    f"Only Anthropic (Claude) supports prompt caching."
                )

            if model_config.api_source == "local" and not model_config.endpoint:
                warnings.append(
                    f"Model '{alias}' uses api_source='local' but no endpoint is specified."
                )

            if model_config.temperature > 1.0 and alias in ["alpha", "beta", "gamma"]:
                warnings.append(
                    f"Model '{alias}' has high temperature ({model_config.temperature}). "
                    f"Consider using lower temperature for production use."
                )

        return warnings

    def _validate_routing(self, config: AgentConfig) -> list[str]:
        """Validate routing configuration."""
        warnings = []

        for complexity, model_alias in config.routing.complexity_mapping.items():
            if model_alias not in config.models:
                warnings.append(
                    f"Routing complexity '{complexity}' maps to model '{model_alias}' which is not defined."
                )

        for fallback in config.routing.fallbacks:
            if fallback not in config.models:
                warnings.append(
                    f"Fallback model '{fallback}' is not defined in models configuration."
                )

        return warnings

    def _validate_conversation(self, config: AgentConfig) -> list[str]:
        """Validate conversation configuration."""
        warnings = []

        skill_selection = config.conversation.skill_selection

        if skill_selection.high_confidence <= skill_selection.low_confidence:
            warnings.append(
                f"high_confidence ({skill_selection.high_confidence}) should be greater than "
                f"low_confidence ({skill_selection.low_confidence})."
            )

        for strategy_name, strategy in config.conversation.strategies.items():
            if strategy.summarize_after and strategy.summarize_after <= strategy.keep_recent:
                warnings.append(
                    f"Strategy '{strategy_name}': summarize_after ({strategy.summarize_after}) "
                    f"should be greater than keep_recent ({strategy.keep_recent})."
                )

        return warnings

    def _validate_observability(self, config: AgentConfig) -> list[str]:
        """Validate observability configuration."""
        warnings = []

        if not config.observability.logging.enabled:
            warnings.append(
                "Logging is disabled. This is not recommended for production use."
            )

        if config.observability.metrics.enabled and config.cache.provider != "redis":
            warnings.append(
                "Metrics are enabled but cache provider is not Redis. "
                "Some cache metrics may not be available."
            )

        if config.observability.tracing.enabled and config.observability.tracing.sample_rate == 1.0:
            warnings.append(
                "Tracing is enabled with 100% sampling. This may impact performance. "
                "Consider using a lower sample rate (e.g., 0.1)."
            )

        return warnings


def validate_config(config: AgentConfig) -> None:
    """
    Validate configuration and print warnings.

    Args:
        config: Agent configuration to validate

    Raises:
        ValueError: If configuration has critical issues
    """
    validator = ConfigValidator()
    is_valid, warnings = validator.validate(config)

    if warnings:
        print("Configuration warnings:")
        for warning in warnings:
            print(f"  - {warning}")

    if not is_valid:
        raise ValueError("Configuration validation failed. Please fix the warnings above.")
