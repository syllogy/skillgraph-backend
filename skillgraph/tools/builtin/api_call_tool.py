"""
API Call Tool - Make HTTP requests to external APIs

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""

from typing import Any, Optional

import aiohttp

from ..base import BaseTool
from ...guardrails.decorators import RateLimitGuardrail


class APICallTool(BaseTool):
    """
    Make HTTP requests to external APIs.

    This is a generic, dumb tool - it just makes HTTP calls.
    Skills are smart - they construct proper requests with auth and params.
    """

    def __init__(self):
        """Initialize API call tool."""
        super().__init__(
            name="api_call",
            description="Make HTTP requests to external APIs",
            signature={
                "method": {
                    "type": str,
                    "required": True,
                    "description": "HTTP method (GET, POST, PUT, DELETE, PATCH)"
                },
                "url": {
                    "type": str,
                    "required": True,
                    "description": "API endpoint URL"
                },
                "headers": {
                    "type": dict,
                    "required": False,
                    "description": "HTTP headers",
                    "default": {}
                },
                "params": {
                    "type": dict,
                    "required": False,
                    "description": "Query parameters",
                    "default": {}
                },
                "body": {
                    "type": dict,
                    "required": False,
                    "description": "Request body (for POST/PUT/PATCH)",
                    "default": None
                },
                "timeout": {
                    "type": int,
                    "required": False,
                    "description": "Request timeout in seconds (default: 30)",
                    "default": 30
                }
            }
        )

        # Add guardrails
        self.add_guardrail(RateLimitGuardrail(max_calls=500, window_seconds=3600))

    async def execute(self, params: dict[str, Any]) -> dict[str, Any]:
        """
        Execute API call.

        Args:
            params:
                - method: HTTP method
                - url: API endpoint
                - headers: HTTP headers
                - params: Query parameters
                - body: Request body
                - timeout: Timeout in seconds

        Returns:
            {
                "success": bool,
                "result": Any,  # Response data (usually dict)
                "error": Optional[str],
                "metadata": {
                    "status_code": int,
                    "headers": dict
                }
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

        # Extract parameters
        method = params["method"].upper()
        url = params["url"]
        headers = params.get("headers", {})
        query_params = params.get("params", {})
        body = params.get("body")
        timeout = params.get("timeout", 30)

        # Validate HTTP method
        valid_methods = ["GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS"]
        if method not in valid_methods:
            return {
                "success": False,
                "result": None,
                "error": f"Invalid HTTP method: {method}"
            }

        try:
            async with aiohttp.ClientSession() as session:
                async with session.request(
                    method=method,
                    url=url,
                    headers=headers,
                    params=query_params,
                    json=body,
                    timeout=aiohttp.ClientTimeout(total=timeout)
                ) as response:
                    # Get response headers
                    response_headers = dict(response.headers)

                    # Try to parse as JSON
                    try:
                        result_data = await response.json()
                    except aiohttp.ContentTypeError:
                        # Not JSON, get as text
                        result_data = await response.text()

                    # Check status code
                    if response.status >= 400:
                        return {
                            "success": False,
                            "result": result_data,
                            "error": f"API error {response.status}",
                            "metadata": {
                                "status_code": response.status,
                                "headers": response_headers
                            }
                        }

                    return {
                        "success": True,
                        "result": result_data,
                        "metadata": {
                            "status_code": response.status,
                            "headers": response_headers,
                            "url": str(response.url)
                        }
                    }

        except aiohttp.ClientTimeout:
            return {
                "success": False,
                "result": None,
                "error": f"API call timeout ({timeout}s exceeded)"
            }
        except aiohttp.ClientError as e:
            return {
                "success": False,
                "result": None,
                "error": f"API call failed: {str(e)}"
            }
        except Exception as e:
            return {
                "success": False,
                "result": None,
                "error": f"Unexpected error: {str(e)}"
            }
