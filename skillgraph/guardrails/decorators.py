"""
Built-in Guardrails - Ready-to-use security checks

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""

import re
from typing import Any, Optional

from .base import Guardrail


class RateLimitGuardrail(Guardrail):
    """
    Prevent abuse by limiting requests per time window.

    Use this to:
    - Protect expensive operations (API calls, LLM queries)
    - Prevent DoS attacks
    - Enforce usage quotas
    """

    def __init__(self, max_calls: int, window_seconds: int):
        """
        Initialize rate limit guardrail.

        Args:
            max_calls: Maximum number of calls allowed
            window_seconds: Time window in seconds
        """
        super().__init__(
            name="rate_limit",
            description=f"Max {max_calls} calls per {window_seconds}s"
        )
        self.max_calls = max_calls
        self.window_seconds = window_seconds

        # Simple in-memory cache (TODO: use Redis in production)
        self._cache: dict[str, list[float]] = {}

    async def check(
        self,
        context: dict[str, Any]
    ) -> tuple[bool, Optional[str]]:
        """Check rate limit."""
        import time

        user_id = context.get("user_id")
        skill_or_tool = context.get("skill_name") or context.get("tool_name")

        if not user_id or not skill_or_tool:
            return True, None  # Can't check without IDs

        # Create cache key
        key = f"{user_id}:{skill_or_tool}"

        # Get current time
        now = time.time()

        # Get previous calls
        if key not in self._cache:
            self._cache[key] = []

        # Remove calls outside window
        self._cache[key] = [
            t for t in self._cache[key]
            if now - t < self.window_seconds
        ]

        # Check if limit exceeded
        if len(self._cache[key]) >= self.max_calls:
            return False, (
                f"Rate limit exceeded: max {self.max_calls} calls "
                f"per {self.window_seconds}s"
            )

        # Add current call
        self._cache[key].append(now)

        return True, None


class ReadOnlyGuardrail(Guardrail):
    """
    Restrict to read-only operations (no writes).

    Use this to:
    - Prevent accidental modifications
    - Enforce least privilege
    - Protect sensitive data
    """

    def __init__(self, allow_writes: bool = False):
        """
        Initialize read-only guardrail.

        Args:
            allow_writes: If True, allow write operations
        """
        super().__init__(
            name="read_only",
            description="Restrict to read-only operations" if not allow_writes else "Allow all operations"
        )
        self.allow_writes = allow_writes

    async def check(
        self,
        context: dict[str, Any]
    ) -> tuple[bool, Optional[str]]:
        """Check for write operations."""
        if self.allow_writes:
            return True, None  # Writes allowed

        tool_name = context.get("tool_name")
        tool_params = context.get("tool_params", {})

        # Check database tool for write operations
        if tool_name == "database":
            query = tool_params.get("query", "").upper()
            write_keywords = [
                "INSERT", "UPDATE", "DELETE", "DROP",
                "ALTER", "TRUNCATE", "CREATE", "REPLACE"
            ]

            if any(keyword in query for keyword in write_keywords):
                return False, "Write operations not allowed for this skill"

        # Check file operations tool
        if tool_name == "file_ops":
            operation = tool_params.get("operation", "").lower()
            if operation in ["write", "delete", "move", "rename"]:
                return False, "File write operations not allowed for this skill"

        return True, None


class SQLInjectionGuardrail(Guardrail):
    """
    Detect and block SQL injection attempts.

    Use this whenever executing raw SQL queries.
    """

    def __init__(self):
        """Initialize SQL injection guardrail."""
        super().__init__(
            name="sql_injection",
            description="Prevent SQL injection attacks"
        )

        # Dangerous SQL patterns
        self.dangerous_patterns = [
            r";\s*(DROP|DELETE|TRUNCATE|ALTER)",  # Multiple statements
            r"--",  # SQL comments
            r"/\*.*\*/",  # Block comments
            r"UNION\s+SELECT",  # Union injection
            r"OR\s+1\s*=\s*1",  # Always true condition
            r"'.*OR.*'.*=.*'",  # String injection
            r"EXEC\s*\(",  # Execute stored proc
            r"xp_cmdshell",  # Command execution
        ]

    async def check(
        self,
        context: dict[str, Any]
    ) -> tuple[bool, Optional[str]]:
        """Check for SQL injection patterns."""
        tool_name = context.get("tool_name")

        if tool_name != "database":
            return True, None  # Not a database query

        tool_params = context.get("tool_params", {})
        query = tool_params.get("query", "")

        # Check for dangerous patterns
        for pattern in self.dangerous_patterns:
            if re.search(pattern, query, re.IGNORECASE):
                return False, "Potentially dangerous SQL detected"

        return True, None


class NoUserDataLeakageGuardrail(Guardrail):
    """
    Prevent accessing other users' private data.

    Use this when querying user-sensitive tables (users, conversations, messages, etc.)
    """

    def __init__(self):
        """Initialize user data leakage guardrail."""
        super().__init__(
            name="no_user_data_leakage",
            description="Prevent accessing other users' data"
        )

        # Tables that contain user-specific data
        self.user_tables = [
            "USERS", "CONVERSATIONS", "MESSAGES",
            "FEEDBACK", "USER_PREFERENCES"
        ]

    async def check(
        self,
        context: dict[str, Any]
    ) -> tuple[bool, Optional[str]]:
        """Check for user data isolation."""
        tool_name = context.get("tool_name")

        if tool_name != "database":
            return True, None  # Not a database query

        user_id = context.get("user_id")
        tool_params = context.get("tool_params", {})
        query = tool_params.get("query", "").upper()

        # Check if querying user-sensitive tables
        is_user_table_query = any(
            table in query for table in self.user_tables
        )

        if not is_user_table_query:
            return True, None  # Not querying user tables

        # Must have user_id filter
        # Look for WHERE user_id = patterns
        has_user_filter = (
            f"USER_ID = '{user_id}'" in query or
            "USER_ID = $" in query or  # Parameterized query
            "WHERE user_id" in query.lower()
        )

        if not has_user_filter:
            return False, "Cannot query user data without user_id filter"

        return True, None


class BrandOwnershipGuardrail(Guardrail):
    """
    Ensure users only access brands they own.

    Use this for brand-specific operations (viewing metrics, editing settings, etc.)
    """

    def __init__(self):
        """Initialize brand ownership guardrail."""
        super().__init__(
            name="brand_ownership",
            description="Ensure user owns the brand being accessed"
        )

        # Simple in-memory cache (TODO: use Redis in production)
        self._ownership_cache: dict[str, set[str]] = {}

    async def check(
        self,
        context: dict[str, Any]
    ) -> tuple[bool, Optional[str]]:
        """Check brand ownership."""
        user_id = context.get("user_id")
        brand_id = context.get("brand_id")

        # Extract brand_id from query if not in context
        if not brand_id:
            query = context.get("query", "").lower()
            tool_params = context.get("tool_params", {})

            # Try to extract from query or tool params
            if "brand" in query or "brand_id" in str(tool_params):
                # For now, pass - proper extraction needs database
                # TODO: Implement proper brand_id extraction
                return True, None

        if not brand_id:
            return True, None  # No brand specified, pass

        # Check ownership (simplified - in production, query database)
        # TODO: Query brand_owners table
        # user_brands = await db.fetch(
        #     "SELECT brand_id FROM brand_owners WHERE user_id = $1",
        #     user_id
        # )

        # For now, assume ownership if user_id is present
        if not user_id:
            return False, "User ID required for brand access"

        return True, None


class QueryTimeoutGuardrail(Guardrail):
    """
    Enforce maximum execution time for operations.

    Use this to:
    - Prevent long-running queries
    - Protect system resources
    - Ensure responsiveness
    """

    def __init__(self, max_seconds: int):
        """
        Initialize query timeout guardrail.

        Args:
            max_seconds: Maximum execution time in seconds
        """
        super().__init__(
            name="query_timeout",
            description=f"Max {max_seconds}s execution time"
        )
        self.max_seconds = max_seconds

    async def check(
        self,
        context: dict[str, Any]
    ) -> tuple[bool, Optional[str]]:
        """
        Check is always True - timeout is enforced during execution.

        This guardrail serves as configuration for the execution layer.
        """
        # Store timeout in context for executor to use
        context["_timeout_seconds"] = self.max_seconds
        return True, None
