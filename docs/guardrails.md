# Guardrails Guide

Learn how to create and apply security guardrails to skills and tools in skillgraph.

---

## Table of Contents

1. [What are Guardrails?](#what-are-guardrails)
2. [Built-in Guardrails](#built-in-guardrails)
3. [Creating Custom Guardrails](#creating-custom-guardrails)
4. [Applying Guardrails](#applying-guardrails)
5. [Best Practices](#best-practices)
6. [Examples](#examples)

---

## What are Guardrails?

**Guardrails** are security checks that execute **before** a skill or tool runs. They:

- **Enforce permissions**: User can only access their own data
- **Prevent abuse**: Rate limiting, quotas
- **Validate inputs**: SQL injection prevention, XSS protection
- **Audit access**: Log security violations
- **Terminate sessions**: Stop execution if guardrail fails

### How Guardrails Work

```
User Request
    ↓
Skill/Tool Execution Request
    ↓
[GUARDRAIL 1] ← Check passes? → Continue
    ↓ No                             ↓ Yes
TERMINATE                    [GUARDRAIL 2] ← Check passes?
Log violation                    ↓ No           ↓ Yes
Return error                  TERMINATE    Execute Skill/Tool
```

If **ANY** guardrail fails:
- Execution stops immediately
- Violation is logged to database
- User receives error message
- Session may be terminated (depending on severity)

---

## Built-in Guardrails

skillgraph ships with several guardrails ready to use:

### 1. RateLimitGuardrail

Prevents abuse by limiting requests per time window.

```python
from skillgraph.guardrails.decorators import RateLimitGuardrail

# Max 100 calls per hour
guardrail = RateLimitGuardrail(
    max_calls=100,
    window_seconds=3600
)
```

**Use when:**
- Protecting expensive operations (API calls, LLM queries)
- Preventing DoS attacks
- Enforcing usage quotas

### 2. BrandOwnershipGuardrail

Ensures users only access brands they own.

```python
from skillgraph.guardrails.decorators import BrandOwnershipGuardrail

guardrail = BrandOwnershipGuardrail()
```

**Use when:**
- Accessing brand-specific data
- Modifying brand settings
- Viewing brand analytics

### 3. NoUserDataLeakageGuardrail

Prevents accessing other users' private data.

```python
from skillgraph.guardrails.decorators import NoUserDataLeakageGuardrail

guardrail = NoUserDataLeakageGuardrail()
```

**Use when:**
- Querying user tables
- Accessing conversations
- Viewing personal information

### 4. ReadOnlyGuardrail

Restricts to read-only operations (no writes).

```python
from skillgraph.guardrails.decorators import ReadOnlyGuardrail

# Default: read-only
guardrail = ReadOnlyGuardrail(allow_writes=False)

# Allow writes
guardrail = ReadOnlyGuardrail(allow_writes=True)
```

**Use when:**
- Skills should only read data
- Preventing accidental modifications
- Enforcing least privilege

### 5. SQLInjectionGuardrail

Detects and blocks SQL injection attempts.

```python
from skillgraph.guardrails.decorators import SQLInjectionGuardrail

guardrail = SQLInjectionGuardrail()
```

**Use when:**
- Using DatabaseTool
- Executing raw SQL
- User input in queries

### 6. QueryTimeoutGuardrail

Enforces maximum execution time.

```python
from skillgraph.guardrails.decorators import QueryTimeoutGuardrail

# Max 30 seconds
guardrail = QueryTimeoutGuardrail(max_seconds=30)
```

**Use when:**
- Preventing long-running queries
- Protecting system resources
- Ensuring responsiveness

---

## Creating Custom Guardrails

### Guardrail Template

```python
"""
Your Custom Guardrail

Copyright 2025 Your Name
Licensed under the Apache License, Version 2.0
"""

from typing import Any, Optional, tuple

from .base import Guardrail


class YourCustomGuardrail(Guardrail):
    """
    Brief description of what this guardrail checks.

    Configuration:
    - config_param1: Description
    - config_param2: Description
    """

    def __init__(self, config_param1: Any, config_param2: Any = None):
        """
        Initialize guardrail.

        Args:
            config_param1: Description
            config_param2: Description (optional)
        """
        super().__init__(
            name="your_custom_guardrail",
            description="Detailed description of the security check"
        )

        self.config_param1 = config_param1
        self.config_param2 = config_param2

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
        # Extract context
        user_id = context.get("user_id")
        query = context.get("query")
        tool_name = context.get("tool_name")
        tool_params = context.get("tool_params", {})

        # Perform your security check
        if self._is_violation(context):
            # Check failed - return error
            return False, "Detailed error message explaining why check failed"

        # Check passed
        return True, None

    def _is_violation(self, context: dict[str, Any]) -> bool:
        """
        Helper method to determine if context violates policy.

        Returns True if violation detected.
        """
        # Your violation detection logic here
        return False
```

---

## Applying Guardrails

### To Skills

```python
from skillgraph.skills.base import BaseSkill
from skillgraph.guardrails.decorators import (
    RateLimitGuardrail,
    BrandOwnershipGuardrail
)

class MySkill(BaseSkill):
    def __init__(self):
        super().__init__(
            name="my_skill",
            description="My custom skill"
        )

        # Add guardrails
        self.add_guardrail(RateLimitGuardrail(100, 3600))
        self.add_guardrail(BrandOwnershipGuardrail())

        # Can also add multiple at once
        self.guardrails.extend([
            RateLimitGuardrail(100, 3600),
            BrandOwnershipGuardrail()
        ])
```

### To Tools

```python
from skillgraph.tools.base import BaseTool
from skillgraph.guardrails.decorators import (
    ReadOnlyGuardrail,
    SQLInjectionGuardrail
)

class MyTool(BaseTool):
    def __init__(self):
        super().__init__(
            name="my_tool",
            description="My custom tool"
        )

        # Add guardrails
        self.add_guardrail(ReadOnlyGuardrail(allow_writes=False))
        self.add_guardrail(SQLInjectionGuardrail())
```

---

## Best Practices

### 1. Layer Multiple Guardrails

Use multiple guardrails for defense-in-depth:

```python
# Good: Multiple layers of protection
self.add_guardrail(RateLimitGuardrail(100, 3600))
self.add_guardrail(BrandOwnershipGuardrail())
self.add_guardrail(NoUserDataLeakageGuardrail())
```

### 2. Fail Secure

Default to denying access if unsure:

```python
async def check(self, context):
    user_id = context.get("user_id")

    # If no user_id, deny
    if not user_id:
        return False, "User ID required"

    # If can't determine ownership, deny
    owner = await self._get_owner(resource_id)
    if owner is None:
        return False, "Could not verify ownership"
```

### 3. Clear Error Messages

Help users understand what went wrong:

```python
# Bad: Vague error
return False, "Access denied"

# Good: Specific error
return False, "Access denied: You don't own brand 'abc-123'"
```

### 4. Log Security Violations

All guardrail failures are automatically logged to `security_violations` table, but you can add custom logging:

```python
async def check(self, context):
    if violation_detected:
        # Custom logging
        await self._log_violation(context, "Attempted SQL injection")

        return False, "Invalid query detected"
```

### 5. Performance Considerations

Guardrails run on **every** execution, so keep them fast:

```python
# Good: Fast check
async def check(self, context):
    # Quick in-memory check
    if context["user_id"] in self.banned_users:
        return False, "User banned"
    return True, None

# Bad: Slow check
async def check(self, context):
    # Slow database query on every request
    user = await db.fetch_one("SELECT * FROM users WHERE id = $1", user_id)
    # ... complex checks ...
```

Cache expensive lookups:

```python
class ExpensiveGuardrail(Guardrail):
    def __init__(self):
        super().__init__(...)
        self._cache = {}  # Simple cache

    async def check(self, context):
        user_id = context["user_id"]

        # Check cache first
        if user_id in self._cache:
            return self._cache[user_id]

        # Expensive check
        result = await self._expensive_check(user_id)

        # Cache result
        self._cache[user_id] = result
        return result
```

### 6. Test Your Guardrails

```python
import pytest
from your_guardrail import YourCustomGuardrail

@pytest.mark.asyncio
async def test_guardrail_passes():
    guardrail = YourCustomGuardrail()

    context = {"user_id": "test-user", "valid": True}
    passed, error = await guardrail.check(context)

    assert passed is True
    assert error is None

@pytest.mark.asyncio
async def test_guardrail_fails():
    guardrail = YourCustomGuardrail()

    context = {"user_id": "test-user", "valid": False}
    passed, error = await guardrail.check(context)

    assert passed is False
    assert "error message" in error
```

---

## Examples

### Example 1: IP Whitelist Guardrail

```python
class IPWhitelistGuardrail(Guardrail):
    """Only allow requests from whitelisted IPs."""

    def __init__(self, allowed_ips: list[str]):
        super().__init__(
            name="ip_whitelist",
            description="Restrict access to whitelisted IPs"
        )
        self.allowed_ips = set(allowed_ips)

    async def check(self, context: dict[str, Any]) -> tuple[bool, Optional[str]]:
        client_ip = context.get("client_ip")

        if not client_ip:
            return False, "Client IP not provided"

        if client_ip not in self.allowed_ips:
            return False, f"Access denied from IP {client_ip}"

        return True, None
```

### Example 2: Time-Based Access Guardrail

```python
from datetime import datetime, time

class BusinessHoursGuardrail(Guardrail):
    """Only allow access during business hours."""

    def __init__(self, start_hour: int = 9, end_hour: int = 17):
        super().__init__(
            name="business_hours",
            description="Restrict access to business hours"
        )
        self.start_hour = start_hour
        self.end_hour = end_hour

    async def check(self, context: dict[str, Any]) -> tuple[bool, Optional[str]]:
        now = datetime.now()
        current_hour = now.hour

        if not (self.start_hour <= current_hour < self.end_hour):
            return False, f"Access only allowed between {self.start_hour}:00 and {self.end_hour}:00"

        return True, None
```

### Example 3: Data Classification Guardrail

```python
class DataClassificationGuardrail(Guardrail):
    """Prevent access to sensitive data based on user role."""

    def __init__(self, max_classification: str):
        super().__init__(
            name="data_classification",
            description="Enforce data classification policies"
        )
        # public < internal < confidential < secret
        self.levels = ["public", "internal", "confidential", "secret"]
        self.max_level_index = self.levels.index(max_classification)

    async def check(self, context: dict[str, Any]) -> tuple[bool, Optional[str]]:
        tool_params = context.get("tool_params", {})

        # Check if accessing classified data
        data_classification = tool_params.get("data_classification", "public")
        data_level_index = self.levels.index(data_classification)

        if data_level_index > self.max_level_index:
            return False, f"Insufficient clearance for {data_classification} data"

        return True, None
```

### Example 4: Cost Limit Guardrail

```python
class CostLimitGuardrail(Guardrail):
    """Prevent operations exceeding cost threshold."""

    def __init__(self, max_cost_usd: float):
        super().__init__(
            name="cost_limit",
            description="Prevent expensive operations"
        )
        self.max_cost_usd = max_cost_usd

    async def check(self, context: dict[str, Any]) -> tuple[bool, Optional[str]]:
        user_id = context.get("user_id")

        # Get user's spending this month
        current_month_cost = await self._get_user_spending(user_id)

        # Estimate cost of this operation
        estimated_cost = await self._estimate_operation_cost(context)

        total_cost = current_month_cost + estimated_cost

        if total_cost > self.max_cost_usd:
            return False, f"Cost limit exceeded: ${total_cost:.2f} > ${self.max_cost_usd:.2f}"

        return True, None

    async def _get_user_spending(self, user_id: str) -> float:
        # Query database for current month spending
        pass

    async def _estimate_operation_cost(self, context: dict) -> float:
        # Estimate cost based on operation type
        pass
```

---

## Guardrail Execution Order

Guardrails execute in the order they're added:

```python
self.add_guardrail(RateLimitGuardrail(...))      # Runs 1st
self.add_guardrail(BrandOwnershipGuardrail())    # Runs 2nd
self.add_guardrail(NoUserDataLeakageGuardrail()) # Runs 3rd
```

**Best practice**: Add cheap/fast guardrails first (like rate limiting) before expensive ones (like database lookups).

---

## Security Violation Logging

All guardrail failures are automatically logged to the `security_violations` table:

```sql
CREATE TABLE security_violations (
    id UUID PRIMARY KEY,
    user_id UUID,
    skill_name VARCHAR(100),
    tool_name VARCHAR(100),
    guardrail_name VARCHAR(100),
    error TEXT,
    context JSONB,
    timestamp TIMESTAMP DEFAULT NOW()
);
```

Query violations:

```sql
-- View recent violations
SELECT * FROM security_violations
ORDER BY timestamp DESC
LIMIT 100;

-- Count violations by user
SELECT user_id, COUNT(*) as violation_count
FROM security_violations
GROUP BY user_id
ORDER BY violation_count DESC;

-- Find users attempting SQL injection
SELECT user_id, COUNT(*) as attempts
FROM security_violations
WHERE guardrail_name = 'sql_injection'
GROUP BY user_id;
```

---

## Need Help?

- Check existing guardrails in `skillgraph/guardrails/decorators.py`
- Read the [Skill Builder Guide](skill_builder.md) for applying guardrails to skills
- See [Tool Builder Guide](tool_builder.md) for applying guardrails to tools
- Open an issue on GitHub for questions
