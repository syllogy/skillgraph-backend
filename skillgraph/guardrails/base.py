"""
Base Guardrail Class

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""

from abc import ABC, abstractmethod
from typing import Any, Optional


class Guardrail(ABC):
    """
    Abstract base class for all guardrails.

    Guardrails are security checks that execute BEFORE a skill or tool runs.
    They enforce permissions, prevent abuse, validate inputs, and audit access.

    If a guardrail fails:
    - Execution stops immediately
    - Violation is logged to database
    - User receives error message
    - Session may be terminated (depending on severity)
    """

    def __init__(self, name: str, description: str):
        """
        Initialize guardrail.

        Args:
            name: Unique guardrail identifier
            description: What this guardrail checks
        """
        self.name = name
        self.description = description

    @abstractmethod
    async def check(
        self,
        context: dict[str, Any]
    ) -> tuple[bool, Optional[str]]:
        """
        Perform the security check.

        Args:
            context: Execution context containing:
                - user_id: Current user ID
                - conversation_id: Current conversation ID
                - query: User's query
                - skill_name: Skill being executed (if applicable)
                - tool_name: Tool being called (if applicable)
                - tool_params: Tool parameters (if applicable)
                - ... (other context)

        Returns:
            (passed, error_message)
            - passed: True if check passes, False if fails
            - error_message: Error message if check fails, None if passes
        """
        pass

    def __repr__(self) -> str:
        """String representation of guardrail."""
        return f"<{self.__class__.__name__}: {self.name}>"
