"""
Database Tool - Execute SQL queries on PostgreSQL

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""

import asyncio
from typing import Any

from ..base import BaseTool
from ...database.connection import DatabaseManager
from ...guardrails.decorators import (
    NoUserDataLeakageGuardrail,
    QueryTimeoutGuardrail,
    RateLimitGuardrail,
    ReadOnlyGuardrail,
    SQLInjectionGuardrail,
)


class DatabaseTool(BaseTool):
    """
    Execute SQL queries on PostgreSQL database.

    This is a generic, dumb tool - it just runs SQL.
    Skills are smart - they construct proper queries with security.
    """

    def __init__(
        self,
        db_manager: DatabaseManager,
        allow_writes: bool = False,
        max_rows: int = 1000
    ):
        """
        Initialize database tool.

        Args:
            db_manager: Database manager instance
            allow_writes: Allow INSERT/UPDATE/DELETE (default: False)
            max_rows: Maximum rows to return (default: 1000)
        """
        super().__init__(
            name="database",
            description="Execute SQL queries on PostgreSQL database",
            signature={
                "query": {
                    "type": str,
                    "required": True,
                    "description": "SQL query to execute"
                },
                "params": {
                    "type": list,
                    "required": False,
                    "description": "Query parameters for parameterized queries",
                    "default": []
                }
            }
        )

        self.db = db_manager
        self.max_rows = max_rows

        # Add guardrails
        self.add_guardrail(RateLimitGuardrail(max_calls=1000, window_seconds=3600))
        self.add_guardrail(SQLInjectionGuardrail())
        self.add_guardrail(NoUserDataLeakageGuardrail())
        self.add_guardrail(ReadOnlyGuardrail(allow_writes=allow_writes))
        self.add_guardrail(QueryTimeoutGuardrail(max_seconds=30))

    async def execute(self, params: dict[str, Any]) -> dict[str, Any]:
        """
        Execute SQL query.

        Args:
            params:
                - query: SQL query
                - params: Query parameters (optional)

        Returns:
            {
                "success": bool,
                "result": list[dict],  # Query results
                "error": Optional[str]
            }
        """
        # Validate params
        validation_error = self.validate_params(params)
        if validation_error:
            return {
                "success": False,
                "result": None,
                "error": validation_error
            }

        query = params["query"]
        query_params = params.get("params", [])

        try:
            # Execute with timeout
            result = await asyncio.wait_for(
                self.db.execute_raw(query, *query_params),
                timeout=30.0  # 30 second timeout
            )

            # Limit rows
            if len(result) > self.max_rows:
                return {
                    "success": True,
                    "result": result[:self.max_rows],
                    "metadata": {
                        "total_rows": len(result),
                        "truncated": True,
                        "warning": f"Results truncated to {self.max_rows} rows"
                    }
                }

            return {
                "success": True,
                "result": result,
                "metadata": {
                    "total_rows": len(result),
                    "truncated": False
                }
            }

        except asyncio.TimeoutError:
            return {
                "success": False,
                "result": None,
                "error": "Query timeout (30s exceeded)"
            }
        except Exception as e:
            return {
                "success": False,
                "result": None,
                "error": f"Database query failed: {str(e)}"
            }
