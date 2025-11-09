"""
Web Search Tool - Search the web using ParallelAPI

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""

import os
from typing import Any, Optional

import aiohttp

from ..base import BaseTool
from ...guardrails.decorators import RateLimitGuardrail


class WebSearchTool(BaseTool):
    """
    Search the web using ParallelAPI.

    This is a generic, dumb tool - it just executes searches.
    Skills are smart - they figure out WHAT to search for.

    API: https://docs.parallel.ai/search-api/search-quickstart
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        processor: str = "base"
    ):
        """
        Initialize web search tool.

        Args:
            api_key: Parallel AI API key (defaults to WEB_SEARCH_API_KEY env var)
            processor: "base" (fast) or "pro" (complex research)
        """
        super().__init__(
            name="web_search",
            description="Search the web and get relevant results",
            signature={
                "query": {
                    "type": str,
                    "required": True,
                    "description": "Search query (natural language or keywords)"
                },
                "max_results": {
                    "type": int,
                    "required": False,
                    "description": "Maximum number of results (default: 5)",
                    "default": 5
                },
                "max_chars_per_result": {
                    "type": int,
                    "required": False,
                    "description": "Max characters per result (default: 1000)",
                    "default": 1000
                }
            }
        )

        # API configuration
        self.api_key = api_key or os.getenv("WEB_SEARCH_API_KEY")
        self.processor = processor
        self.base_url = "https://api.parallel.ai/v1beta/search"

        if not self.api_key:
            raise ValueError(
                "Parallel AI API key required. "
                "Set WEB_SEARCH_API_KEY environment variable or pass api_key parameter."
            )

        # Add guardrails
        self.add_guardrail(RateLimitGuardrail(max_calls=100, window_seconds=3600))

    async def execute(self, params: dict[str, Any]) -> dict[str, Any]:
        """
        Execute web search.

        Args:
            params:
                - query: Search query
                - max_results: Max number of results
                - max_chars_per_result: Max chars per excerpt

        Returns:
            {
                "success": bool,
                "result": [
                    {
                        "url": str,
                        "title": str,
                        "excerpts": [str]
                    }
                ],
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

        # Extract parameters
        query = params["query"]
        max_results = params.get("max_results", 5)
        max_chars_per_result = params.get("max_chars_per_result", 1000)

        # Prepare API request
        request_body = {
            "objective": query,
            "processor": self.processor,
            "max_results": max_results,
            "max_chars_per_result": max_chars_per_result
        }

        try:
            # Make API request
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    self.base_url,
                    headers={
                        "x-api-key": self.api_key,
                        "Content-Type": "application/json"
                    },
                    json=request_body,
                    timeout=aiohttp.ClientTimeout(total=60)  # 60s timeout
                ) as response:
                    if response.status != 200:
                        error_text = await response.text()
                        return {
                            "success": False,
                            "result": None,
                            "error": f"API error {response.status}: {error_text}"
                        }

                    data = await response.json()

                    # Parse results
                    results = []
                    for item in data.get("results", []):
                        results.append({
                            "url": item.get("url", ""),
                            "title": item.get("title", ""),
                            "excerpts": item.get("excerpts", [])
                        })

                    return {
                        "success": True,
                        "result": results,
                        "metadata": {
                            "search_id": data.get("search_id"),
                            "num_results": len(results),
                            "query": query
                        }
                    }

        except aiohttp.ClientTimeout:
            return {
                "success": False,
                "result": None,
                "error": "Web search timeout (60s exceeded)"
            }
        except Exception as e:
            return {
                "success": False,
                "result": None,
                "error": f"Web search failed: {str(e)}"
            }
