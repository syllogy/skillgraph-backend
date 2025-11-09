"""
Function Call Parser - Parses LLM function calls from streamed output

Detects and extracts function calls when LLM uses backup mechanism.

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""
import logging
import re
import xml.etree.ElementTree as ET
from typing import Optional, List, Dict, Any

logger = logging.getLogger(__name__)


class FunctionCall:
    """Represents a parsed function call from LLM output."""

    def __init__(self, name: str, parameters: Dict[str, str]):
        """
        Args:
            name: Function/skill name
            parameters: Dictionary of parameter name -> value
        """
        self.name = name
        self.parameters = parameters

    def __repr__(self) -> str:
        return f"FunctionCall(name={self.name}, parameters={self.parameters})"


class FunctionCallParser:
    """
    Parses function calls from LLM streaming output.

    Detects patterns like:
    <function_calls>
    <invoke name="web_search">
    <parameter name="query">LED bulbs</parameter>
    </invoke>
    </function_calls>
    """

    def __init__(self):
        """Initialize parser."""
        self.buffer = ""
        self.in_function_call = False
        self.function_calls: List[FunctionCall] = []

    def add_chunk(self, chunk: str) -> tuple[str, Optional[List[FunctionCall]]]:
        """
        Add a chunk of text from LLM stream.

        Args:
            chunk: Text chunk from LLM

        Returns:
            Tuple of (visible_text, function_calls_if_complete)
            - visible_text: Text that should be shown to user (excludes function call XML)
            - function_calls_if_complete: List of FunctionCall objects if parsing is complete, None otherwise
        """
        self.buffer += chunk

        # Check if function call block started
        if "<function_calls>" in self.buffer and not self.in_function_call:
            self.in_function_call = True
            # Return text before function call
            parts = self.buffer.split("<function_calls>", 1)
            visible_text = parts[0]
            self.buffer = "<function_calls>" + parts[1]
            return visible_text, None

        # Check if function call block completed
        if self.in_function_call and "</function_calls>" in self.buffer:
            # Extract complete function call XML
            try:
                # Parse the function calls
                function_calls = self._parse_function_calls(self.buffer)

                # Return any text after function calls
                parts = self.buffer.split("</function_calls>", 1)
                remaining_text = parts[1] if len(parts) > 1 else ""

                # Reset state
                self.buffer = remaining_text
                self.in_function_call = False

                return remaining_text, function_calls

            except Exception as e:
                logger.error(f"[FUNCTION_PARSER] Failed to parse function calls: {e}")
                # If parsing fails, treat as regular text
                self.in_function_call = False
                text = self.buffer
                self.buffer = ""
                return text, None

        # If we're in a function call, don't show text yet
        if self.in_function_call:
            return "", None

        # Normal text, not in function call
        text = self.buffer
        self.buffer = ""
        return text, None

    def _parse_function_calls(self, xml_text: str) -> List[FunctionCall]:
        """
        Parse function call XML.

        Args:
            xml_text: XML text containing function calls

        Returns:
            List of FunctionCall objects
        """
        logger.info(f"[FUNCTION_PARSER] Parsing function call XML")
        logger.info(f"[FUNCTION_PARSER] XML: {xml_text[:500]}...")

        function_calls = []

        try:
            # Parse XML
            root = ET.fromstring(xml_text)

            # Find all <invoke> elements
            for invoke in root.findall("invoke"):
                name = invoke.get("name")
                if not name:
                    logger.warning(f"[FUNCTION_PARSER] Found <invoke> without name attribute")
                    continue

                # Extract parameters
                parameters = {}
                for param in invoke.findall("parameter"):
                    param_name = param.get("name")
                    param_value = param.text or ""
                    if param_name:
                        parameters[param_name] = param_value

                function_call = FunctionCall(name=name, parameters=parameters)
                function_calls.append(function_call)
                logger.info(f"[FUNCTION_PARSER]   Found function call: {function_call}")

        except ET.ParseError as e:
            logger.error(f"[FUNCTION_PARSER] XML parse error: {e}")
            raise

        logger.info(f"[FUNCTION_PARSER] ✓ Parsed {len(function_calls)} function call(s)")
        return function_calls

    def reset(self):
        """Reset parser state."""
        self.buffer = ""
        self.in_function_call = False
        self.function_calls = []
