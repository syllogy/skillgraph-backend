"""
Calculator Skill - Perform mathematical calculations

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""

import json
import re
from typing import Any, Optional

from ..base import BaseSkill
from ...llm.base import BaseLLM
from ...guardrails.decorators import RateLimitGuardrail


class CalculatorSkill(BaseSkill):
    """
    Perform mathematical calculations safely.

    This is a SMART skill - it:
    - Uses LLM to extract mathematical expression
    - Validates and sanitizes the expression
    - Evaluates safely
    - Provides clear results
    """

    def __init__(self):
        """Initialize calculator skill."""
        super().__init__(
            name="calculator",
            description="Perform mathematical calculations and solve math problems",
            render_mode="llm_synthesis",  # LLM synthesizes with explanation
            render_type=None,  # Not needed for LLM synthesis
            cacheable=False,  # Don't cache calculations (cheap to re-compute)
            cache_ttl_minutes=0,
            use_cases=[
                "Basic arithmetic (add, subtract, multiply, divide)",
                "Advanced math (powers, roots, logarithms)",
                "Percentage calculations",
                "Unit conversions"
            ],
            example_queries=[
                "What's 25 * 4?",
                "Calculate 15% of 200",
                "What is 2^10?",
                "Solve 3x + 5 = 20"
            ],
            keywords=[
                "calculate", "math", "compute", "solve",
                "plus", "minus", "times", "divide",
                "add", "subtract", "multiply",
                "sum", "total", "percentage", "percent"
            ]
        )

        # Add guardrails
        self.add_guardrail(RateLimitGuardrail(max_calls=200, window_seconds=3600))

    async def is_relevant(
        self,
        query: str,
        context: dict[str, Any],
        llm: Optional[BaseLLM] = None
    ) -> tuple[bool, float]:
        """Determine if query is a math problem."""
        query_lower = query.lower()

        # Math keywords
        math_keywords = ["calculate", "compute", "solve", "what is", "what's"]
        if any(keyword in query_lower for keyword in math_keywords):
            # Check if contains numbers or math symbols
            if re.search(r'\d+|[\+\-\*/\^]', query):
                return True, 0.90

        # Arithmetic operation words
        operation_words = ["plus", "minus", "times", "divide", "add", "subtract", "multiply"]
        if any(word in query_lower for word in operation_words):
            return True, 0.85

        # Percentage
        if "percent" in query_lower or "%" in query:
            return True, 0.80

        return False, 0.0

    async def execute(
        self,
        query: str,
        context: dict[str, Any],
        llm: BaseLLM,
        tools: dict[str, Any]
    ) -> dict[str, Any]:
        """
        Execute calculation.

        Steps:
        1. Use LLM to extract mathematical expression
        2. Validate and sanitize expression
        3. Evaluate safely
        4. Format result nicely
        """
        try:
            # Step 1: Extract mathematical expression using LLM
            expression = await self._extract_expression(query, llm)

            if not expression:
                return {
                    "success": False,
                    "error": "Could not extract mathematical expression from query"
                }

            # Step 2: Validate expression
            if not self._is_safe_expression(expression):
                return {
                    "success": False,
                    "error": f"Unsafe or invalid expression: {expression}"
                }

            # Step 3: Evaluate
            result = self._evaluate(expression)

            # Step 4: Format response for LLM synthesis
            # LLM will synthesize this into a natural language explanation
            return {
                "success": True,
                "render_mode": "llm_synthesis",
                "result": {
                    "expression": expression,
                    "result": result,
                    "formatted": f"{expression} = {result}"
                },
                "metadata": {
                    "skill": "calculator",
                    "query": query
                }
            }

        except Exception as e:
            return {
                "success": False,
                "error": f"Calculation failed: {str(e)}"
            }

    async def _extract_expression(
        self,
        query: str,
        llm: BaseLLM
    ) -> Optional[str]:
        """
        Extract mathematical expression from query.

        Args:
            query: User's question
            llm: LLM instance

        Returns:
            Mathematical expression as string
        """
        prompt = f"""
Extract the mathematical expression from this query and convert it to Python syntax.

Query: "{query}"

Rules:
- Convert words to symbols: "plus" → "+", "minus" → "-", "times"/"multiply" → "*", "divide" → "/"
- Convert "to the power of"/"squared" → "**"
- Use only numbers and operators: +, -, *, /, **, (, )
- Return ONLY the expression, nothing else
- For percentages, calculate the value (e.g., "15% of 200" → "0.15 * 200")

Examples:
- "What's 25 times 4?" → "25 * 4"
- "Calculate 15% of 200" → "0.15 * 200"
- "2 to the power of 10" → "2 ** 10"

Expression:"""

        response = await llm.generate(
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,  # Deterministic
            max_tokens=100
        )

        expression = response.content.strip()

        # Clean up
        expression = expression.replace("=", "").strip()

        return expression if expression else None

    def _is_safe_expression(self, expression: str) -> bool:
        """
        Validate expression is safe to evaluate.

        Only allow numbers, basic operators, and parentheses.
        """
        # Allowed characters: digits, operators, parentheses, decimal, space
        allowed_pattern = r'^[\d\+\-\*/\(\)\.\s\*]+$'

        if not re.match(allowed_pattern, expression):
            return False

        # No function calls or variable names
        dangerous_patterns = [
            r'[a-zA-Z_]',  # No letters (except in ** operator)
            r'__',  # No dunder methods
            r';',  # No statement separators
        ]

        for pattern in dangerous_patterns:
            if re.search(pattern, expression):
                return False

        return True

    def _evaluate(self, expression: str) -> float:
        """
        Safely evaluate mathematical expression.

        Args:
            expression: Mathematical expression

        Returns:
            Numeric result

        Raises:
            Exception if evaluation fails
        """
        # Use eval with restricted globals/locals
        # This is safe because we validated the expression
        result = eval(
            expression,
            {"__builtins__": {}},  # No built-in functions
            {}  # No variables
        )

        # Round to reasonable precision
        if isinstance(result, float):
            return round(result, 6)

        return result
