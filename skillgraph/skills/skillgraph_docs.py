"""
Skillgraph Documentation Skill - RAG-based Q&A about skillgraph.

This skill provides answers to questions about skillgraph by reading
and searching through the documentation files.

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""
import logging
import os
from pathlib import Path
from typing import List, Dict, Optional

from ..tools import Tool, ToolCategory

logger = logging.getLogger(__name__)

# Path to docs directory
DOCS_DIR = Path(__file__).parent.parent.parent / "docs"
README_PATH = Path(__file__).parent.parent.parent / "README.md"


class ListDocsFilesTool(Tool):
    """Tool to list all available documentation files."""

    def __init__(self):
        super().__init__(
            name="list_docs_files",
            description="List all available skillgraph documentation files. Use this to see what documentation is available.",
            category=ToolCategory.SYSTEM,
            parameters={
                "type": "object",
                "properties": {},
                "required": [],
            },
        )

    async def execute(self, **kwargs) -> Dict:
        """List all documentation files."""
        try:
            docs_files = []

            # List all .md files in docs/
            if DOCS_DIR.exists():
                for md_file in DOCS_DIR.glob("*.md"):
                    docs_files.append({
                        "file": f"docs/{md_file.name}",
                        "title": md_file.stem.replace("_", " ").title(),
                        "path": str(md_file),
                    })

            # Add README.md
            if README_PATH.exists():
                docs_files.append({
                    "file": "README.md",
                    "title": "README",
                    "path": str(README_PATH),
                })

            docs_files.sort(key=lambda x: x["file"])

            logger.info(f"[LIST_DOCS] Found {len(docs_files)} documentation files")

            return {
                "success": True,
                "files": docs_files,
                "count": len(docs_files),
            }

        except Exception as e:
            logger.error(f"[LIST_DOCS] Failed: {e}")
            return {
                "success": False,
                "error": str(e),
                "files": [],
            }


class ReadDocFileTool(Tool):
    """Tool to read a specific documentation file."""

    def __init__(self):
        super().__init__(
            name="read_doc_file",
            description="Read the contents of a specific documentation file. Use this to get detailed information from a doc file.",
            category=ToolCategory.SYSTEM,
            parameters={
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Path to the doc file (e.g., 'docs/setup_guide.md', 'README.md')",
                    }
                },
                "required": ["file_path"],
            },
        )

    async def execute(self, file_path: str, **kwargs) -> Dict:
        """Read a documentation file."""
        try:
            # Resolve path
            if file_path.startswith("docs/"):
                full_path = DOCS_DIR / file_path.replace("docs/", "")
            elif file_path == "README.md":
                full_path = README_PATH
            else:
                full_path = DOCS_DIR / file_path

            if not full_path.exists():
                return {
                    "success": False,
                    "error": f"File not found: {file_path}",
                    "content": "",
                }

            with open(full_path, "r", encoding="utf-8") as f:
                content = f.read()

            logger.info(f"[READ_DOC] Read {file_path} ({len(content)} chars)")

            return {
                "success": True,
                "file": file_path,
                "content": content,
                "length": len(content),
            }

        except Exception as e:
            logger.error(f"[READ_DOC] Failed to read {file_path}: {e}")
            return {
                "success": False,
                "error": str(e),
                "content": "",
            }


class SearchDocsTool(Tool):
    """Tool to search for keywords across all documentation files."""

    def __init__(self):
        super().__init__(
            name="search_docs",
            description="Search for keywords or phrases across all documentation files. Returns matching sections.",
            category=ToolCategory.SYSTEM,
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query (keywords or phrase)",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of results to return (default 5)",
                        "default": 5,
                    }
                },
                "required": ["query"],
            },
        )

    async def execute(self, query: str, max_results: int = 5, **kwargs) -> Dict:
        """Search documentation files."""
        try:
            results = []
            query_lower = query.lower()

            # Search in all doc files
            all_files = []

            # Add docs/*.md files
            if DOCS_DIR.exists():
                all_files.extend(list(DOCS_DIR.glob("*.md")))

            # Add README.md
            if README_PATH.exists():
                all_files.append(README_PATH)

            for file_path in all_files:
                try:
                    with open(file_path, "r", encoding="utf-8") as f:
                        content = f.read()

                    # Search for query in content
                    if query_lower in content.lower():
                        # Extract matching sections
                        lines = content.split("\n")
                        for i, line in enumerate(lines):
                            if query_lower in line.lower():
                                # Get surrounding context (3 lines before and after)
                                start = max(0, i - 3)
                                end = min(len(lines), i + 4)
                                context = "\n".join(lines[start:end])

                                results.append({
                                    "file": str(file_path.relative_to(file_path.parent.parent)),
                                    "line_number": i + 1,
                                    "match": line.strip(),
                                    "context": context,
                                })

                                if len(results) >= max_results:
                                    break

                    if len(results) >= max_results:
                        break

                except Exception as e:
                    logger.warning(f"[SEARCH_DOCS] Failed to search {file_path}: {e}")
                    continue

            logger.info(f"[SEARCH_DOCS] Found {len(results)} matches for '{query}'")

            return {
                "success": True,
                "query": query,
                "results": results,
                "count": len(results),
            }

        except Exception as e:
            logger.error(f"[SEARCH_DOCS] Failed: {e}")
            return {
                "success": False,
                "error": str(e),
                "results": [],
            }


async def skillgraph_docs_skill(
    user_message: str,
    conversation_history: List[Dict],
    tools: Dict[str, Tool],
    llm_client,
    **kwargs
) -> Dict:
    """
    Skillgraph Documentation Skill - Answers questions about skillgraph using RAG.

    This skill:
    1. Analyzes the user's question
    2. Searches/reads relevant documentation
    3. Synthesizes an answer based on the docs
    4. Returns the answer with source citations

    Args:
        user_message: User's question about skillgraph
        conversation_history: Previous messages
        tools: Available tools (list_docs_files, read_doc_file, search_docs)
        llm_client: LLM client for generating responses
        **kwargs: Additional arguments

    Returns:
        Dict with skill result including answer and sources
    """
    logger.info(f"[SKILLGRAPH_DOCS] Processing question: {user_message}")

    try:
        # Step 1: Search for relevant content
        search_tool = tools.get("search_docs")
        if not search_tool:
            return {
                "success": False,
                "error": "search_docs tool not available",
            }

        # Extract key terms for search
        search_result = await search_tool.execute(query=user_message, max_results=10)

        if not search_result["success"] or not search_result["results"]:
            # If search fails, try listing all docs and reading README
            list_tool = tools.get("list_docs_files")
            read_tool = tools.get("read_doc_file")

            if list_tool and read_tool:
                docs_list = await list_tool.execute()
                readme_content = await read_tool.execute(file_path="README.md")

                context = f"Available docs: {[d['file'] for d in docs_list.get('files', [])]}\n\n"
                context += f"README content:\n{readme_content.get('content', '')[:2000]}"
            else:
                context = "No documentation found."
        else:
            # Build context from search results
            context = "Relevant documentation sections:\n\n"
            for result in search_result["results"]:
                context += f"## From {result['file']} (line {result['line_number']}):\n"
                context += f"{result['context']}\n\n"

        # Step 2: Generate answer using LLM
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a helpful assistant that answers questions about skillgraph, "
                    "an agentic AI framework. Use the provided documentation to give accurate, "
                    "detailed answers. Always cite your sources by mentioning which doc file "
                    "the information came from. If you can't find the answer in the docs, say so."
                ),
            },
            {
                "role": "user",
                "content": f"Question: {user_message}\n\nDocumentation:\n{context}\n\nPlease answer the question based on the documentation above.",
            },
        ]

        # Use utility LLM (Haiku) for quick responses
        response = await llm_client.chat(
            messages=messages,
            temperature=0.3,
            max_tokens=2000,
        )

        answer = response.get("content", "I couldn't generate an answer.")

        # Extract sources
        sources = []
        if search_result.get("results"):
            seen_files = set()
            for result in search_result["results"]:
                file = result["file"]
                if file not in seen_files:
                    sources.append({"file": file})
                    seen_files.add(file)

        logger.info(f"[SKILLGRAPH_DOCS] Generated answer with {len(sources)} sources")

        return {
            "success": True,
            "question": user_message,
            "answer": answer,
            "sources": sources,
            "skill_name": "skillgraph_docs",
        }

    except Exception as e:
        logger.error(f"[SKILLGRAPH_DOCS] Failed: {e}")
        return {
            "success": False,
            "error": str(e),
            "answer": "Sorry, I encountered an error while searching the documentation.",
        }
