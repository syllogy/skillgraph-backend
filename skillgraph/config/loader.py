"""
Configuration loader with environment variable substitution.

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""

import os
import re
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

from .models import AgentConfig


class ConfigLoader:
    """
    Loads configuration from YAML files with environment variable substitution.

    Environment variables can be referenced in YAML using ${VAR_NAME} syntax.
    Example: database_url: ${DATABASE_URL}
    """

    ENV_VAR_PATTERN = re.compile(r"\$\{([^}]+)\}")

    def __init__(self, env_file: str = ".env"):
        """
        Initialize configuration loader.

        Args:
            env_file: Path to .env file for loading environment variables
        """
        if Path(env_file).exists():
            load_dotenv(env_file)

    def _substitute_env_vars(self, value: Any) -> Any:
        """
        Recursively substitute environment variables in configuration values.

        Args:
            value: Configuration value (str, dict, list, etc.)

        Returns:
            Value with environment variables substituted

        Raises:
            ValueError: If required environment variable is not set
        """
        if isinstance(value, str):
            matches = self.ENV_VAR_PATTERN.findall(value)
            for var_name in matches:
                env_value = os.getenv(var_name)
                if env_value is None:
                    raise ValueError(
                        f"Environment variable '{var_name}' is not set but required in configuration"
                    )
                value = value.replace(f"${{{var_name}}}", env_value)
            return value

        elif isinstance(value, dict):
            return {k: self._substitute_env_vars(v) for k, v in value.items()}

        elif isinstance(value, list):
            return [self._substitute_env_vars(item) for item in value]

        else:
            return value

    def load_yaml(self, config_path: str) -> dict[str, Any]:
        """
        Load YAML configuration file.

        Args:
            config_path: Path to YAML configuration file

        Returns:
            Parsed configuration dictionary

        Raises:
            FileNotFoundError: If configuration file does not exist
            yaml.YAMLError: If YAML parsing fails
        """
        config_file = Path(config_path)
        if not config_file.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")

        with open(config_file, "r", encoding="utf-8") as f:
            raw_config = yaml.safe_load(f)

        if raw_config is None:
            raise ValueError(f"Configuration file is empty: {config_path}")

        return self._substitute_env_vars(raw_config)

    def load_config(self, config_path: str) -> AgentConfig:
        """
        Load and validate configuration.

        Args:
            config_path: Path to YAML configuration file

        Returns:
            Validated AgentConfig instance

        Raises:
            FileNotFoundError: If configuration file does not exist
            ValueError: If configuration is invalid
        """
        raw_config = self.load_yaml(config_path)

        try:
            config = AgentConfig(**raw_config)
        except Exception as e:
            raise ValueError(f"Invalid configuration: {e}") from e

        return config


def load_config(config_path: str = "agent.config.yml", env_file: str = ".env") -> AgentConfig:
    """
    Convenience function to load configuration.

    Args:
        config_path: Path to YAML configuration file
        env_file: Path to .env file

    Returns:
        Validated AgentConfig instance

    Example:
        >>> config = load_config("agent.config.yml")
        >>> print(config.models["alpha"].model)
        claude-sonnet-4-20250514
    """
    loader = ConfigLoader(env_file=env_file)
    return loader.load_config(config_path)
