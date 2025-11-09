"""
Tool Registry - Central registry for all tools

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""

from typing import Any, Optional

from .base import BaseTool


class ToolRegistry:
    """
    Central registry for all tools.

    Manages tool lifecycle:
    - Registration
    - Retrieval
    - Listing

    Loads tools from:
    - Built-in (shipped with skillgraph)
    - Custom (user-defined in their codebase)
    """

    def __init__(self):
        """Initialize tool registry."""
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        """
        Register a tool.

        Args:
            tool: Tool instance to register
        """
        if tool.name in self._tools:
            print(f"[ToolRegistry] Warning: Overwriting existing tool: {tool.name}")

        self._tools[tool.name] = tool
        print(f"[ToolRegistry] Registered tool: {tool.name}")

    def get(self, name: str) -> Optional[BaseTool]:
        """
        Get tool by name.

        Args:
            name: Tool name

        Returns:
            Tool instance if found, None otherwise
        """
        return self._tools.get(name)

    def get_all(self) -> dict[str, BaseTool]:
        """
        Get all registered tools.

        Returns:
            Dict mapping tool names to tool instances
        """
        return self._tools.copy()

    def list_tools(self) -> list[dict[str, Any]]:
        """
        List all tools with metadata.

        Returns:
            List of tool metadata dicts
        """
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "signature": tool.signature,
                "guardrails": [g.name for g in tool.guardrails]
            }
            for tool in self._tools.values()
        ]

    def remove(self, name: str) -> bool:
        """
        Remove a tool from registry.

        Args:
            name: Tool name

        Returns:
            True if tool was removed, False if not found
        """
        if name in self._tools:
            del self._tools[name]
            print(f"[ToolRegistry] Removed tool: {name}")
            return True
        return False

    def __len__(self) -> int:
        """Get number of registered tools."""
        return len(self._tools)

    def __contains__(self, name: str) -> bool:
        """Check if tool is registered."""
        return name in self._tools

    def __repr__(self) -> str:
        """String representation of registry."""
        return f"<ToolRegistry: {len(self._tools)} tools registered>"

    async def load_builtin_tools(self) -> None:
        """
        Load built-in tools (web_search, database, api_call, file_ops).

        These tools are shipped with skillgraph.
        """
        try:
            from .builtin.web_search_tool import WebSearchTool
            from .builtin.database_tool import DatabaseTool
            from .builtin.api_call_tool import APICallTool
            from .builtin.file_ops_tool import FileOpsTool

            # Initialize and register tools
            # Note: Tools may fail to initialize if API keys are missing
            # We'll register them anyway and let them handle the errors

            try:
                web_search = WebSearchTool()
                self.register(web_search)
            except Exception as e:
                print(f"[ToolRegistry] Could not load web_search tool: {e}")

            try:
                database = DatabaseTool()
                self.register(database)
            except Exception as e:
                print(f"[ToolRegistry] Could not load database tool: {e}")

            try:
                api_call = APICallTool()
                self.register(api_call)
            except Exception as e:
                print(f"[ToolRegistry] Could not load api_call tool: {e}")

            try:
                file_ops = FileOpsTool()
                self.register(file_ops)
            except Exception as e:
                print(f"[ToolRegistry] Could not load file_ops tool: {e}")

            print(f"[ToolRegistry] Loaded {len(self._tools)} built-in tools")

        except ImportError as e:
            print(f"[ToolRegistry] Failed to import built-in tools: {e}")
