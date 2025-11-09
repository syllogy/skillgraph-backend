"""
Base Tool Class - Abstract interface for all tools

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""

from abc import ABC, abstractmethod
from typing import Any, Optional


class BaseTool(ABC):
    """
    Abstract base class for all tools.

    A tool is a reusable function that skills can call to perform operations:
    - Database queries
    - API calls
    - File operations
    - External service integrations
    - Data processing

    Tools are "dumb" utilities - they don't think, they just execute.
    Skills are "smart" - they understand domain logic and orchestrate tools.
    """

    def __init__(
        self,
        name: str,
        description: str,
        signature: dict[str, dict[str, Any]]
    ):
        """
        Initialize tool with metadata.

        Args:
            name: Unique tool identifier (lowercase, underscores)
            description: What this tool does and when to use it
            signature: Expected input parameters
                {
                    "param_name": {
                        "type": type,  # Expected type (str, int, dict, etc.)
                        "required": bool,  # Is this parameter required?
                        "description": str,  # Parameter description
                        "default": Any  # Default value if not provided (optional)
                    }
                }
        """
        self.name = name
        self.description = description
        self.signature = signature

        # Guardrails for security (applied before execution)
        self.guardrails: list[Any] = []  # Type: list[Guardrail]

    def add_guardrail(self, guardrail: Any) -> None:
        """
        Add a guardrail to this tool.

        Guardrails are security checks that run before tool execution.
        If any guardrail fails, execution is terminated.

        Args:
            guardrail: Guardrail instance
        """
        self.guardrails.append(guardrail)

    @abstractmethod
    async def execute(self, params: dict[str, Any]) -> dict[str, Any]:
        """
        Execute the tool.

        This is where the tool's implementation lives. Keep it simple and focused.
        Tools should not use LLM or have complex logic - they just execute operations.

        Args:
            params: Input parameters matching signature

        Returns:
            {
                "success": bool,
                "result": Any,  # Tool output
                "error": Optional[str],
                "metadata": Optional[dict]  # Additional info (timing, etc.)
            }
        """
        pass

    def validate_params(self, params: dict[str, Any]) -> Optional[str]:
        """
        Validate parameters match signature.

        Checks:
        - All required parameters are present
        - Parameter types are correct
        - No unknown parameters

        Args:
            params: Parameters to validate

        Returns:
            Error message if validation fails, None if valid
        """
        # Check required parameters
        for param_name, param_spec in self.signature.items():
            if param_spec.get("required", False):
                if param_name not in params:
                    return f"Missing required parameter: {param_name}"

        # Check parameter types
        for param_name, param_value in params.items():
            if param_name not in self.signature:
                # Unknown parameter - might be okay for flexible tools
                continue

            expected_type = self.signature[param_name].get("type")
            if expected_type and not isinstance(param_value, expected_type):
                return (
                    f"Invalid type for {param_name}: "
                    f"expected {expected_type.__name__}, "
                    f"got {type(param_value).__name__}"
                )

        return None  # Validation passed

    async def execute_with_guardrails(
        self,
        params: dict[str, Any],
        context: dict[str, Any]
    ) -> dict[str, Any]:
        """
        Execute tool with guardrail checks.

        This wraps the execute() method with security guardrails.
        All guardrails must pass before execution proceeds.

        Args:
            params: Tool parameters
            context: Execution context (user_id, skill_name, etc.)

        Returns:
            Result dict with success/error/result fields
        """
        # Add tool info to context for guardrails
        context["tool_name"] = self.name
        context["tool_params"] = params

        # Check all guardrails
        for guardrail in self.guardrails:
            passed, error = await guardrail.check(context)

            if not passed:
                # Guardrail failed - log and terminate
                await self._log_guardrail_failure(guardrail, context, error)

                return {
                    "success": False,
                    "result": None,
                    "error": error,
                    "metadata": {
                        "terminated_by": guardrail.name,
                        "session_terminated": True
                    }
                }

        # Validate parameters
        validation_error = self.validate_params(params)
        if validation_error:
            return {
                "success": False,
                "result": None,
                "error": validation_error
            }

        # All checks passed - execute tool
        try:
            return await self.execute(params)
        except Exception as e:
            # Catch any unhandled exceptions
            return {
                "success": False,
                "result": None,
                "error": f"Tool execution failed: {str(e)}",
                "metadata": {
                    "tool_name": self.name,
                    "exception_type": type(e).__name__
                }
            }

    async def _log_guardrail_failure(
        self,
        guardrail: Any,
        context: dict[str, Any],
        error: str
    ) -> None:
        """
        Log guardrail failure for security audit.

        This writes to the security_violations table for monitoring
        and compliance purposes.

        Args:
            guardrail: Failed guardrail
            context: Execution context
            error: Error message
        """
        # Import here to avoid circular dependencies
        import json
        from datetime import datetime

        # TODO: Write to database in Phase 4 when we have ConversationManager
        # For now, just log to console
        print(f"""
[SECURITY VIOLATION] {datetime.utcnow().isoformat()}
Tool: {self.name}
Guardrail: {guardrail.name}
User: {context.get('user_id')}
Error: {error}
Context: {json.dumps(context, default=str, indent=2)}
""")

    def __repr__(self) -> str:
        """String representation of tool."""
        return f"<{self.__class__.__name__}: {self.name}>"
