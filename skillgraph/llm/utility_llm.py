"""
Utility LLM wrapper with specialized lightweight operations.

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""

import json
from typing import Any, Optional

from .base import BaseLLM, LLMMessage


class UtilityLLM:
    """
    Utility LLM wrapper for lightweight operations.

    Uses a small/cheap model (GPT-4o-mini, Haiku, Qwen, etc.) for:
    - Keyword extraction
    - Message summarization
    - Classification
    - Strategy selection
    - Other lightweight tasks

    The underlying model is configurable via agent.config.yml.
    """

    def __init__(self, llm: BaseLLM) -> None:
        """
        Initialize utility LLM wrapper.

        Args:
            llm: Base LLM instance (should be lightweight/cheap model)
        """
        self.llm = llm

    async def extract_keywords(
        self,
        message: str,
        max_keywords: int = 5
    ) -> list[str]:
        """
        Extract keywords from message.

        Args:
            message: Message text to extract keywords from
            max_keywords: Maximum number of keywords to extract

        Returns:
            List of extracted keywords
        """
        prompt = f"""Extract the {max_keywords} most important keywords from this message.
Return ONLY a JSON array of keywords, nothing else.

Message: {message}

Keywords (JSON array):"""

        messages = [LLMMessage(role="user", content=prompt)]
        response = await self.llm.generate(messages, temperature=0.1, max_tokens=100)

        try:
            # Parse JSON response
            keywords = json.loads(response.content)
            if isinstance(keywords, list):
                return keywords[:max_keywords]
            return []
        except json.JSONDecodeError:
            # Fallback: split by commas or newlines
            content = response.content.strip('[]"\n ')
            return [k.strip() for k in content.split(',')][:max_keywords]

    async def summarize(
        self,
        messages: list[str],
        max_length: int = 200
    ) -> str:
        """
        Summarize a list of messages.

        Args:
            messages: List of message texts to summarize
            max_length: Maximum summary length in words

        Returns:
            Summary text
        """
        combined = "\n".join([f"- {msg}" for msg in messages])
        prompt = f"""Summarize the following conversation in {max_length} words or less.
Focus on key points, decisions, and important information.

Conversation:
{combined}

Summary:"""

        llm_messages = [LLMMessage(role="user", content=prompt)]
        response = await self.llm.generate(llm_messages, temperature=0.3, max_tokens=max_length * 2)

        return response.content.strip()

    async def select_strategy(
        self,
        conversation_history: list[dict[str, str]]
    ) -> str:
        """
        Select conversation strategy based on initial messages.

        Args:
            conversation_history: First few messages of conversation

        Returns:
            Strategy name ("lightweight" or "detailed")
        """
        messages_text = "\n".join([
            f"{msg['role']}: {msg['content']}"
            for msg in conversation_history[:3]
        ])

        prompt = f"""Based on these initial messages, determine if this conversation needs:
- "lightweight" strategy: simple queries, short context
- "detailed" strategy: complex topics, needs full context

Respond with ONLY one word: lightweight or detailed

Messages:
{messages_text}

Strategy:"""

        messages = [LLMMessage(role="user", content=prompt)]
        response = await self.llm.generate(messages, temperature=0.1, max_tokens=10)

        strategy = response.content.strip().lower()
        return "detailed" if "detailed" in strategy else "lightweight"

    async def index_message(
        self,
        message: str
    ) -> dict[str, Any]:
        """
        Extract metadata for message indexing.

        Args:
            message: Message text to index

        Returns:
            Dict with metadata (keywords, topics, entities, etc.)
        """
        prompt = f"""Extract indexing metadata from this message as JSON:
- keywords: list of 5 important keywords
- topics: list of 3 main topics
- intent: user's intent (question/statement/request/feedback)
- entities: list of named entities (people, places, organizations)

Message: {message}

Return ONLY valid JSON, nothing else:"""

        messages = [LLMMessage(role="user", content=prompt)]
        response = await self.llm.generate(messages, temperature=0.1, max_tokens=300)

        try:
            metadata = json.loads(response.content)
            return metadata
        except json.JSONDecodeError:
            # Fallback metadata
            return {
                "keywords": [],
                "topics": [],
                "intent": "unknown",
                "entities": []
            }

    async def classify_learning(
        self,
        feedback: str,
        skill_name: str
    ) -> dict[str, Any]:
        """
        Classify feedback into learning type and extract insights.

        Args:
            feedback: User feedback text
            skill_name: Name of skill being evaluated

        Returns:
            Dict with learning classification
        """
        prompt = f"""Classify this feedback for the "{skill_name}" skill.

Feedback: {feedback}

Extract as JSON:
- learning_type: "pattern" | "improvement" | "failure" | "success"
- confidence: 0.0 to 1.0 (how confident in this classification)
- key_insight: one sentence key learning
- suggested_action: what to do with this learning

Return ONLY valid JSON:"""

        messages = [LLMMessage(role="user", content=prompt)]
        response = await self.llm.generate(messages, temperature=0.2, max_tokens=200)

        try:
            classification = json.loads(response.content)
            return classification
        except json.JSONDecodeError:
            # Fallback classification
            return {
                "learning_type": "improvement",
                "confidence": 0.5,
                "key_insight": feedback[:100],
                "suggested_action": "review feedback"
            }

    async def validate_json(
        self,
        text: str,
        expected_schema: Optional[dict[str, Any]] = None
    ) -> dict[str, Any]:
        """
        Extract and validate JSON from text.

        Args:
            text: Text potentially containing JSON
            expected_schema: Optional schema description

        Returns:
            Parsed JSON dict
        """
        schema_hint = ""
        if expected_schema:
            schema_hint = f"\nExpected schema: {json.dumps(expected_schema)}"

        prompt = f"""Extract valid JSON from this text.{schema_hint}

Text: {text}

Return ONLY the valid JSON, nothing else:"""

        messages = [LLMMessage(role="user", content=prompt)]
        response = await self.llm.generate(messages, temperature=0.0, max_tokens=500)

        try:
            return json.loads(response.content)
        except json.JSONDecodeError:
            # Try to extract JSON from markdown code blocks
            content = response.content
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]

            try:
                return json.loads(content.strip())
            except json.JSONDecodeError:
                return {}

    async def classify_query_complexity(
        self,
        query: str
    ) -> str:
        """
        Classify query complexity for routing.

        Args:
            query: User query

        Returns:
            Complexity level ("simple", "medium", "complex")
        """
        prompt = f"""Classify this query's complexity:
- "simple": basic factual question, quick lookup
- "medium": requires reasoning, moderate complexity
- "complex": multi-step reasoning, analysis, complex topic

Query: {query}

Respond with ONLY one word: simple, medium, or complex

Complexity:"""

        messages = [LLMMessage(role="user", content=prompt)]
        response = await self.llm.generate(messages, temperature=0.1, max_tokens=10)

        complexity = response.content.strip().lower()
        if "simple" in complexity:
            return "simple"
        elif "complex" in complexity:
            return "complex"
        else:
            return "medium"

    async def detect_language(
        self,
        text: str
    ) -> str:
        """
        Detect language of text.

        Args:
            text: Text to detect language from

        Returns:
            ISO 639-1 language code (e.g., "en", "es", "fr")
        """
        prompt = f"""What language is this text in?
Respond with ONLY the two-letter ISO 639-1 language code (e.g., en, es, fr, de, zh).

Text: {text}

Language code:"""

        messages = [LLMMessage(role="user", content=prompt)]
        response = await self.llm.generate(messages, temperature=0.0, max_tokens=5)

        return response.content.strip().lower()[:2]

    @property
    def model_name(self) -> str:
        """Get underlying model name."""
        return self.llm.model

    @property
    def provider(self) -> str:
        """Get underlying provider."""
        return self.llm.provider
