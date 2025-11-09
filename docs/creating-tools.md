# Creating Tools in skillgraph

**Complete guide to building custom tools for skillgraph skills**

## Table of Contents

1. [What is a Tool?](#what-is-a-tool)
2. [Tools vs Skills](#tools-vs-skills)
3. [Creating a Simple Tool](#creating-a-simple-tool)
4. [Tool Parameters](#tool-parameters)
5. [Async Operations](#async-operations)
6. [Error Handling](#error-handling)
7. [Testing Tools](#testing-tools)
8. [Built-in Tools](#built-in-tools)
9. [Best Practices](#best-practices)
10. [Examples](#examples)

---

## What is a Tool?

A **tool** is a **dumb utility** that performs a specific action:
- Makes an API call
- Queries a database
- Reads/writes files
- Performs calculations
- Executes system commands

Tools have **no intelligence** - they just execute what they're told.

**Key Difference:**
- **Tool**: "Fetch weather data from API"
- **Skill**: "Understand user wants weather, extract city, call weather tool, format response"

---

## Tools vs Skills

| Aspect | Tool | Skill |
|--------|------|-------|
| **Intelligence** | None (dumb utility) | Smart (understands intent) |
| **Purpose** | Execute specific action | Orchestrate tools + LLM |
| **LLM Access** | No | Yes |
| **Decision Making** | No | Yes |
| **Example** | `web_search.execute("Paris weather")` | `weather_skill.execute("What's the weather like?")` |

**Flow:**
```
User Query
    ↓
Skill (smart - understands intent)
    ↓
Tool (dumb - executes action)
    ↓
Result
```

---

## Creating a Simple Tool

### Step 1: Create Tool File

Create a new file in `skillgraph/tools/custom/`:

```python
# skillgraph/tools/custom/my_tool.py

from skillgraph.tools.base import BaseTool
from typing import Any, Optional

class MyCustomTool(BaseTool):
    """
    Description of what your tool does.

    Example:
        tool = MyCustomTool()
        result = await tool.execute(param1="value", param2=123)
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        **kwargs
    ):
        """
        Initialize tool with configuration.

        Args:
            api_key: Optional API key for external service
            **kwargs: Additional configuration
        """
        super().__init__(
            name="my_custom_tool",
            description="Short description of what this tool does"
        )

        self.api_key = api_key or os.getenv("MY_TOOL_API_KEY")
        self.config = kwargs
```

### Step 2: Implement execute()

Every tool must implement the `execute()` method:

```python
async def execute(
    self,
    **kwargs: Any
) -> dict[str, Any]:
    """
    Execute the tool's main functionality.

    Args:
        **kwargs: Tool-specific parameters

    Returns:
        Dictionary with results

    Raises:
        ValueError: If required parameters missing
        RuntimeError: If execution fails
    """
    # 1. Validate parameters
    required_param = kwargs.get("required_param")
    if not required_param:
        raise ValueError("required_param is required")

    # 2. Execute action
    try:
        result = await self._do_something(required_param)

        # 3. Return results
        return {
            "success": True,
            "data": result,
            "metadata": {
                "tool": self.name,
                "timestamp": datetime.utcnow().isoformat()
            }
        }

    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "metadata": {
                "tool": self.name
            }
        }

async def _do_something(self, param: str) -> Any:
    """
    Internal helper method.
    """
    # Tool logic here
    pass
```

### Step 3: Register Tool

Add your tool to the registry:

```python
# In skillgraph/tools/registry.py

async def load_custom_tools(self) -> None:
    """Load custom tools."""
    from .custom.my_tool import MyCustomTool

    custom_tools = [
        MyCustomTool(api_key="your-api-key"),
        # ... other custom tools
    ]

    for tool in custom_tools:
        self.register(tool)
```

---

## Tool Parameters

### Parameter Validation

Always validate parameters in `execute()`:

```python
async def execute(self, **kwargs):
    # Required parameters
    url = kwargs.get("url")
    if not url:
        raise ValueError("url parameter is required")

    # Optional parameters with defaults
    method = kwargs.get("method", "GET")
    timeout = kwargs.get("timeout", 30)
    headers = kwargs.get("headers", {})

    # Type validation
    if not isinstance(timeout, (int, float)):
        raise TypeError("timeout must be a number")

    # Value validation
    if method not in ["GET", "POST", "PUT", "DELETE"]:
        raise ValueError(f"Invalid method: {method}")

    # Continue with execution...
```

### Parameter Documentation

Document all parameters clearly:

```python
async def execute(
    self,
    **kwargs: Any
) -> dict[str, Any]:
    """
    Execute API call.

    Args:
        **kwargs: API parameters
            url (str, required): API endpoint URL
            method (str, optional): HTTP method (GET, POST, etc.). Default: "GET"
            headers (dict, optional): HTTP headers. Default: {}
            body (dict, optional): Request body for POST/PUT. Default: None
            timeout (int, optional): Request timeout in seconds. Default: 30

    Returns:
        {
            "success": bool,
            "data": Any,  # Response data
            "status_code": int,  # HTTP status code
            "metadata": dict
        }

    Raises:
        ValueError: If url is missing or invalid
        RuntimeError: If API call fails

    Example:
        result = await api_tool.execute(
            url="https://api.example.com/data",
            method="POST",
            body={"key": "value"}
        )
    """
```

---

## Async Operations

Tools should use async/await for I/O operations:

### HTTP Requests

```python
import aiohttp

async def execute(self, **kwargs):
    url = kwargs.get("url")

    async with aiohttp.ClientSession() as session:
        async with session.get(url) as response:
            data = await response.json()

    return {
        "success": True,
        "data": data
    }
```

### Database Queries

```python
async def execute(self, **kwargs):
    query = kwargs.get("query")

    async with self.db_pool.acquire() as conn:
        results = await conn.fetch(query)

    return {
        "success": True,
        "data": [dict(row) for row in results]
    }
```

### File Operations

```python
import aiofiles

async def execute(self, **kwargs):
    file_path = kwargs.get("file_path")

    async with aiofiles.open(file_path, 'r') as f:
        content = await f.read()

    return {
        "success": True,
        "data": content
    }
```

---

## Error Handling

### Standard Error Patterns

```python
async def execute(self, **kwargs):
    try:
        # Validation errors
        url = kwargs.get("url")
        if not url:
            raise ValueError("url is required")

        # Execution
        async with aiohttp.ClientSession() as session:
            async with session.get(url, timeout=30) as response:
                if response.status != 200:
                    raise RuntimeError(f"API returned {response.status}")

                data = await response.json()

        return {
            "success": True,
            "data": data
        }

    except ValueError as e:
        # Parameter validation errors
        return {
            "success": False,
            "error": str(e),
            "error_type": "validation_error"
        }

    except aiohttp.ClientError as e:
        # Network errors
        return {
            "success": False,
            "error": f"Network error: {e}",
            "error_type": "network_error"
        }

    except Exception as e:
        # Unexpected errors
        logger.error(f"Tool execution failed: {e}", exc_info=True)
        return {
            "success": False,
            "error": f"Unexpected error: {e}",
            "error_type": "unknown_error"
        }
```

### Retry Logic

```python
from tenacity import retry, stop_after_attempt, wait_exponential

class ResilientTool(BaseTool):
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10)
    )
    async def _call_api(self, url: str) -> dict:
        """API call with automatic retry."""
        async with aiohttp.ClientSession() as session:
            async with session.get(url) as response:
                response.raise_for_status()
                return await response.json()

    async def execute(self, **kwargs):
        url = kwargs.get("url")

        try:
            data = await self._call_api(url)
            return {"success": True, "data": data}
        except Exception as e:
            return {"success": False, "error": str(e)}
```

---

## Testing Tools

### Unit Tests

```python
# tests/test_my_tool.py

import pytest
from skillgraph.tools.custom.my_tool import MyCustomTool

@pytest.mark.asyncio
async def test_tool_success():
    tool = MyCustomTool()

    result = await tool.execute(
        required_param="test_value"
    )

    assert result["success"] == True
    assert "data" in result


@pytest.mark.asyncio
async def test_tool_validation_error():
    tool = MyCustomTool()

    # Missing required parameter
    result = await tool.execute()

    assert result["success"] == False
    assert "required_param" in result["error"]


@pytest.mark.asyncio
async def test_tool_network_error():
    tool = MyCustomTool()

    with pytest.raises(RuntimeError):
        await tool.execute(
            url="https://invalid-url-that-doesnt-exist.com"
        )
```

### Mocking External Services

```python
from unittest.mock import AsyncMock, patch

@pytest.mark.asyncio
async def test_tool_with_mock():
    tool = MyCustomTool()

    # Mock external API call
    with patch('aiohttp.ClientSession.get') as mock_get:
        mock_response = AsyncMock()
        mock_response.status = 200
        mock_response.json.return_value = {"result": "mocked"}
        mock_get.return_value.__aenter__.return_value = mock_response

        result = await tool.execute(url="https://api.example.com")

        assert result["success"] == True
        assert result["data"]["result"] == "mocked"
```

---

## Built-in Tools

skillgraph includes these built-in tools:

### 1. **web_search** - Web Search Tool

```python
web_search = tools.get("web_search")
results = await web_search.execute(
    query="Python tutorials",
    max_results=5
)
```

### 2. **database** - Database Query Tool

```python
database = tools.get("database")
results = await database.execute(
    query="SELECT * FROM users WHERE active = true",
    params={"limit": 100}
)
```

### 3. **api_call** - HTTP API Tool

```python
api_call = tools.get("api_call")
response = await api_call.execute(
    url="https://api.example.com/data",
    method="POST",
    headers={"Authorization": "Bearer token"},
    body={"key": "value"}
)
```

### 4. **file_ops** - File Operations Tool

```python
file_ops = tools.get("file_ops")

# Read file
content = await file_ops.execute(
    operation="read",
    file_path="/path/to/file.txt"
)

# Write file
await file_ops.execute(
    operation="write",
    file_path="/path/to/file.txt",
    content="Hello, world!"
)

# List directory
files = await file_ops.execute(
    operation="list",
    directory="/path/to/dir"
)
```

### 5. **calculator** - Mathematical Calculator Tool

```python
calculator = tools.get("calculator")
result = await calculator.execute(
    expression="(25 + 15) * 2 / 10"
)
# Returns: {"success": True, "result": 8.0}
```

---

## Best Practices

### 1. **Single Responsibility**

Each tool should do ONE thing well:

```python
# ❌ Too many responsibilities
class MultiTool(BaseTool):
    async def execute(self, **kwargs):
        if kwargs.get("action") == "search":
            return await self._search()
        elif kwargs.get("action") == "analyze":
            return await self._analyze()
        # ... more actions

# ✅ Single responsibility
class SearchTool(BaseTool):
    async def execute(self, **kwargs):
        return await self._search(kwargs.get("query"))

class AnalyzeTool(BaseTool):
    async def execute(self, **kwargs):
        return await self._analyze(kwargs.get("data"))
```

### 2. **Stateless Design**

Tools should not maintain state between calls:

```python
# ❌ Stateful
class BadTool(BaseTool):
    def __init__(self):
        super().__init__(...)
        self.last_result = None  # Don't do this

    async def execute(self, **kwargs):
        result = await self._fetch()
        self.last_result = result  # State mutation
        return result

# ✅ Stateless
class GoodTool(BaseTool):
    async def execute(self, **kwargs):
        result = await self._fetch()
        return result  # No state mutation
```

### 3. **Clear Return Format**

Always return consistent dictionary format:

```python
async def execute(self, **kwargs):
    # Success case
    return {
        "success": True,
        "data": result_data,
        "metadata": {
            "tool": self.name,
            "timestamp": datetime.utcnow().isoformat(),
            "execution_time_ms": 123
        }
    }

    # Error case
    return {
        "success": False,
        "error": "Error description",
        "error_type": "validation_error|network_error|unknown_error",
        "metadata": {
            "tool": self.name
        }
    }
```

### 4. **Timeout Protection**

Always set timeouts for external calls:

```python
async def execute(self, **kwargs):
    timeout = kwargs.get("timeout", 30)  # Default 30s

    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout)) as session:
            async with session.get(url) as response:
                return await response.json()
    except asyncio.TimeoutError:
        return {
            "success": False,
            "error": f"Request timed out after {timeout}s"
        }
```

### 5. **Resource Cleanup**

Use context managers for proper resource cleanup:

```python
async def execute(self, **kwargs):
    # ✅ Automatic cleanup
    async with aiohttp.ClientSession() as session:
        async with session.get(url) as response:
            data = await response.json()

    # ✅ Manual cleanup with try/finally
    conn = await self.pool.acquire()
    try:
        result = await conn.fetch(query)
    finally:
        await self.pool.release(conn)
```

### 6. **Logging**

Add informative logging:

```python
import logging

logger = logging.getLogger(__name__)

async def execute(self, **kwargs):
    url = kwargs.get("url")
    logger.info(f"[{self.name}] Calling API: {url}")

    try:
        result = await self._call_api(url)
        logger.info(f"[{self.name}] API call succeeded")
        return {"success": True, "data": result}
    except Exception as e:
        logger.error(f"[{self.name}] API call failed: {e}", exc_info=True)
        return {"success": False, "error": str(e)}
```

---

## Examples

### Example 1: Weather API Tool

```python
class WeatherAPITool(BaseTool):
    """Fetch weather data from external API."""

    def __init__(self, api_key: str):
        super().__init__(
            name="weather_api",
            description="Fetch current weather data"
        )
        self.api_key = api_key

    async def execute(self, **kwargs) -> dict:
        """
        Get weather for a city.

        Args:
            city (str): City name
            units (str, optional): "metric" or "imperial". Default: "metric"
        """
        city = kwargs.get("city")
        if not city:
            raise ValueError("city parameter is required")

        units = kwargs.get("units", "metric")

        url = f"https://api.weather.com/v1/current"
        params = {
            "city": city,
            "units": units,
            "apikey": self.api_key
        }

        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(url, params=params, timeout=10) as response:
                    if response.status != 200:
                        raise RuntimeError(f"API returned {response.status}")

                    data = await response.json()

            return {
                "success": True,
                "data": {
                    "city": city,
                    "temperature": data["temp"],
                    "conditions": data["conditions"],
                    "humidity": data["humidity"]
                }
            }
        except Exception as e:
            logger.error(f"Weather API call failed: {e}")
            return {
                "success": False,
                "error": str(e)
            }
```

### Example 2: Database Query Tool

```python
class DatabaseTool(BaseTool):
    """Execute database queries."""

    def __init__(self, db_pool):
        super().__init__(
            name="database",
            description="Query PostgreSQL database"
        )
        self.pool = db_pool

    async def execute(self, **kwargs) -> dict:
        """
        Execute SQL query.

        Args:
            query (str): SQL query
            params (dict, optional): Query parameters
        """
        query = kwargs.get("query")
        if not query:
            raise ValueError("query parameter is required")

        params = kwargs.get("params", {})

        async with self.pool.acquire() as conn:
            try:
                results = await conn.fetch(query, *params.values())

                return {
                    "success": True,
                    "data": [dict(row) for row in results],
                    "row_count": len(results)
                }
            except Exception as e:
                logger.error(f"Database query failed: {e}")
                return {
                    "success": False,
                    "error": str(e)
                }
```

### Example 3: File Upload Tool

```python
class FileUploadTool(BaseTool):
    """Upload files to cloud storage."""

    def __init__(self, bucket_name: str, credentials: dict):
        super().__init__(
            name="file_upload",
            description="Upload files to S3"
        )
        self.bucket = bucket_name
        self.s3_client = boto3.client('s3', **credentials)

    async def execute(self, **kwargs) -> dict:
        """
        Upload file to S3.

        Args:
            file_path (str): Local file path
            dest_key (str): Destination S3 key
            public (bool, optional): Make file public. Default: False
        """
        file_path = kwargs.get("file_path")
        dest_key = kwargs.get("dest_key")

        if not file_path or not dest_key:
            raise ValueError("file_path and dest_key are required")

        is_public = kwargs.get("public", False)

        try:
            # Upload file
            extra_args = {}
            if is_public:
                extra_args["ACL"] = "public-read"

            await asyncio.to_thread(
                self.s3_client.upload_file,
                file_path,
                self.bucket,
                dest_key,
                ExtraArgs=extra_args
            )

            # Generate URL
            url = f"https://{self.bucket}.s3.amazonaws.com/{dest_key}"

            return {
                "success": True,
                "data": {
                    "url": url,
                    "bucket": self.bucket,
                    "key": dest_key
                }
            }
        except Exception as e:
            logger.error(f"File upload failed: {e}")
            return {
                "success": False,
                "error": str(e)
            }
```

---

## Next Steps

- [Creating Skills →](./creating-skills.md)
- [Architecture Overview →](./architecture.md)
- [API Reference →](./api-reference.md)
