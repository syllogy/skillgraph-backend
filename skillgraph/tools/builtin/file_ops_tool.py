"""
File Operations Tool - Read, write, and manage files

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""

import os
from pathlib import Path
from typing import Any, Optional

import aiofiles

from ..base import BaseTool
from ...guardrails.decorators import RateLimitGuardrail, ReadOnlyGuardrail


class FileOpsTool(BaseTool):
    """
    Read, write, and manage files in workspace.

    This is a generic, dumb tool - it just performs file operations.
    Skills are smart - they decide what to read/write and where.
    """

    def __init__(
        self,
        workspace_dir: str,
        allow_writes: bool = False,
        max_file_size: int = 10 * 1024 * 1024  # 10MB
    ):
        """
        Initialize file operations tool.

        Args:
            workspace_dir: Root directory for file operations
            allow_writes: Allow write operations (default: False)
            max_file_size: Maximum file size in bytes (default: 10MB)
        """
        super().__init__(
            name="file_ops",
            description="Read, write, and manage files",
            signature={
                "operation": {
                    "type": str,
                    "required": True,
                    "description": "Operation: read, write, delete, list, exists"
                },
                "path": {
                    "type": str,
                    "required": True,
                    "description": "File path (relative to workspace)"
                },
                "content": {
                    "type": str,
                    "required": False,
                    "description": "Content to write (for write operation)"
                },
                "encoding": {
                    "type": str,
                    "required": False,
                    "description": "File encoding (default: utf-8)",
                    "default": "utf-8"
                }
            }
        )

        self.workspace_dir = Path(workspace_dir).resolve()
        self.max_file_size = max_file_size

        # Create workspace if doesn't exist
        self.workspace_dir.mkdir(parents=True, exist_ok=True)

        # Add guardrails
        self.add_guardrail(RateLimitGuardrail(max_calls=1000, window_seconds=3600))
        self.add_guardrail(ReadOnlyGuardrail(allow_writes=allow_writes))

    def _resolve_path(self, path: str) -> tuple[Path, Optional[str]]:
        """
        Resolve and validate file path.

        Returns:
            (resolved_path, error_message)
            - resolved_path: Resolved path if valid
            - error_message: Error if path is invalid
        """
        # Remove leading slashes
        path = path.lstrip("/")

        # Resolve path
        full_path = (self.workspace_dir / path).resolve()

        # Security check: prevent directory traversal
        try:
            full_path.relative_to(self.workspace_dir)
        except ValueError:
            return None, f"Access denied: path '{path}' is outside workspace"

        return full_path, None

    async def execute(self, params: dict[str, Any]) -> dict[str, Any]:
        """
        Execute file operation.

        Args:
            params:
                - operation: read, write, delete, list, exists
                - path: File path
                - content: Content to write (for write operation)
                - encoding: File encoding

        Returns:
            {
                "success": bool,
                "result": Any,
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

        operation = params["operation"].lower()
        path = params["path"]
        encoding = params.get("encoding", "utf-8")

        # Resolve path
        full_path, path_error = self._resolve_path(path)
        if path_error:
            return {
                "success": False,
                "result": None,
                "error": path_error
            }

        try:
            if operation == "read":
                return await self._read_file(full_path, encoding)

            elif operation == "write":
                content = params.get("content")
                if content is None:
                    return {
                        "success": False,
                        "result": None,
                        "error": "Content required for write operation"
                    }
                return await self._write_file(full_path, content, encoding)

            elif operation == "delete":
                return await self._delete_file(full_path)

            elif operation == "list":
                return await self._list_directory(full_path)

            elif operation == "exists":
                return await self._check_exists(full_path)

            else:
                return {
                    "success": False,
                    "result": None,
                    "error": f"Unknown operation: {operation}"
                }

        except Exception as e:
            return {
                "success": False,
                "result": None,
                "error": f"File operation failed: {str(e)}"
            }

    async def _read_file(
        self,
        path: Path,
        encoding: str
    ) -> dict[str, Any]:
        """Read file content."""
        if not path.exists():
            return {
                "success": False,
                "result": None,
                "error": f"File not found: {path.name}"
            }

        if not path.is_file():
            return {
                "success": False,
                "result": None,
                "error": f"Not a file: {path.name}"
            }

        # Check file size
        file_size = path.stat().st_size
        if file_size > self.max_file_size:
            return {
                "success": False,
                "result": None,
                "error": f"File too large: {file_size} bytes (max: {self.max_file_size})"
            }

        async with aiofiles.open(path, 'r', encoding=encoding) as f:
            content = await f.read()

        return {
            "success": True,
            "result": content,
            "metadata": {
                "file_size": file_size,
                "encoding": encoding
            }
        }

    async def _write_file(
        self,
        path: Path,
        content: str,
        encoding: str
    ) -> dict[str, Any]:
        """Write file content."""
        # Create parent directory if doesn't exist
        path.parent.mkdir(parents=True, exist_ok=True)

        async with aiofiles.open(path, 'w', encoding=encoding) as f:
            await f.write(content)

        return {
            "success": True,
            "result": f"File written: {path.name}",
            "metadata": {
                "bytes_written": len(content.encode(encoding)),
                "encoding": encoding
            }
        }

    async def _delete_file(self, path: Path) -> dict[str, Any]:
        """Delete file."""
        if not path.exists():
            return {
                "success": False,
                "result": None,
                "error": f"File not found: {path.name}"
            }

        if path.is_dir():
            return {
                "success": False,
                "result": None,
                "error": f"Cannot delete directory: {path.name}"
            }

        path.unlink()

        return {
            "success": True,
            "result": f"File deleted: {path.name}"
        }

    async def _list_directory(self, path: Path) -> dict[str, Any]:
        """List directory contents."""
        if not path.exists():
            return {
                "success": False,
                "result": None,
                "error": f"Directory not found: {path.name}"
            }

        if not path.is_dir():
            # If path is a file, list parent directory
            path = path.parent

        items = []
        for item in path.iterdir():
            items.append({
                "name": item.name,
                "type": "directory" if item.is_dir() else "file",
                "size": item.stat().st_size if item.is_file() else None
            })

        return {
            "success": True,
            "result": items,
            "metadata": {
                "directory": str(path.relative_to(self.workspace_dir)),
                "item_count": len(items)
            }
        }

    async def _check_exists(self, path: Path) -> dict[str, Any]:
        """Check if file/directory exists."""
        exists = path.exists()

        return {
            "success": True,
            "result": {
                "exists": exists,
                "type": "directory" if path.is_dir() else "file" if path.is_file() else None
            }
        }
