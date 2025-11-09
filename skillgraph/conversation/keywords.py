"""
Keyword Enricher - Extracts keywords from messages for enhanced recall

Uses Utility LLM to extract relevant keywords from messages and enriches
them for better searchability.

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""
from typing import List, Dict, Any
import json

from ..llm.base import BaseLLM


class KeywordEnricher:
    """
    Extracts and enriches keywords from messages.

    Features:
    - Keyword extraction via Utility LLM
    - Context-aware keyword selection
    - Deduplication and normalization
    - Domain-specific keyword expansion
    """

    def __init__(self, utility_llm: BaseLLM):
        """
        Initialize KeywordEnricher.

        Args:
            utility_llm: Utility LLM for keyword extraction (Qwen 0.6B)
        """
        self.utility_llm = utility_llm

    async def extract_keywords(
        self,
        content: str,
        role: str,
        context: Dict[str, Any] = None,
        max_keywords: int = 10,
    ) -> List[str]:
        """
        Extract keywords from message content.

        Extracts:
        - Named entities (people, companies, products)
        - Technical terms
        - Action verbs
        - Key concepts
        - Domain-specific terms

        Args:
            content: Message content
            role: Message role (user/assistant)
            context: Optional conversation context
            max_keywords: Maximum keywords to extract

        Returns:
            List of keywords
        """
        # Build prompt for keyword extraction
        context_str = ""
        if context:
            context_str = f"\n\nConversation Context:\n{json.dumps(context, indent=2)}"

        prompt = f"""Extract {max_keywords} most important keywords from this {role} message.

Message: {content}{context_str}

Keywords should be:
- Specific and relevant
- Include named entities (people, companies, products, locations)
- Include technical terms and domain-specific language
- Include action verbs if relevant
- Normalized (lowercase, singular form)

Return keywords as a JSON array:
["keyword1", "keyword2", "keyword3"]

Return ONLY the JSON array."""

        response = await self.utility_llm.generate(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=150,
            temperature=0.3,
        )

        # Parse JSON response
        try:
            keywords = json.loads(response)
            if not isinstance(keywords, list):
                keywords = []
        except json.JSONDecodeError:
            # Fallback: extract keywords from response text
            keywords = self._fallback_extract(response)

        # Normalize and deduplicate
        keywords = self._normalize_keywords(keywords)

        return keywords[:max_keywords]

    async def enrich_message(
        self,
        content: str,
        existing_keywords: List[str],
    ) -> List[str]:
        """
        Enrich message with additional contextual keywords.

        Takes existing keywords and adds:
        - Synonyms
        - Related terms
        - Broader concepts
        - Domain-specific expansions

        Args:
            content: Original message content
            existing_keywords: Already extracted keywords

        Returns:
            Enriched keyword list
        """
        if not existing_keywords:
            return []

        prompt = f"""Given these keywords extracted from a message, suggest related keywords for better searchability.

Original Message: {content}

Existing Keywords: {', '.join(existing_keywords)}

Suggest 5 additional related keywords:
- Synonyms
- Related concepts
- Broader terms
- Domain-specific variations

Return as JSON array:
["related1", "related2", "related3"]

Return ONLY the JSON array."""

        response = await self.utility_llm.generate(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=100,
            temperature=0.4,
        )

        # Parse JSON response
        try:
            enriched = json.loads(response)
            if not isinstance(enriched, list):
                enriched = []
        except json.JSONDecodeError:
            enriched = []

        # Combine and normalize
        all_keywords = existing_keywords + enriched
        all_keywords = self._normalize_keywords(all_keywords)

        return all_keywords

    def _normalize_keywords(self, keywords: List[str]) -> List[str]:
        """
        Normalize keywords: lowercase, deduplicate, sort.

        Args:
            keywords: Raw keywords

        Returns:
            Normalized keywords
        """
        # Convert to lowercase
        normalized = [k.lower().strip() for k in keywords if k and k.strip()]

        # Remove duplicates while preserving order
        seen = set()
        unique = []
        for keyword in normalized:
            if keyword not in seen:
                seen.add(keyword)
                unique.append(keyword)

        # Filter out very short keywords (< 2 chars) and very long (> 50 chars)
        filtered = [k for k in unique if 2 <= len(k) <= 50]

        return filtered

    def _fallback_extract(self, text: str) -> List[str]:
        """
        Fallback keyword extraction if JSON parsing fails.

        Simple heuristic-based extraction.

        Args:
            text: Raw text response

        Returns:
            Extracted keywords
        """
        # Split by common delimiters
        text = text.replace('[', '').replace(']', '').replace('"', '').replace("'", '')
        keywords = [k.strip() for k in text.split(',') if k.strip()]

        return keywords[:10]

    async def batch_extract_keywords(
        self,
        messages: List[Dict[str, str]],
        max_keywords: int = 10,
    ) -> Dict[int, List[str]]:
        """
        Extract keywords from multiple messages in batch.

        More efficient than individual extraction for large batches.

        Args:
            messages: List of message dicts with 'content' and 'role'
            max_keywords: Max keywords per message

        Returns:
            Dictionary mapping message index to keywords
        """
        results = {}

        # TODO: Optimize with parallel processing or batch LLM calls
        for idx, msg in enumerate(messages):
            keywords = await self.extract_keywords(
                content=msg.get("content", ""),
                role=msg.get("role", "user"),
                max_keywords=max_keywords,
            )
            results[idx] = keywords

        return results

    def filter_by_domain(
        self,
        keywords: List[str],
        domain_terms: List[str],
        threshold: float = 0.5,
    ) -> List[str]:
        """
        Filter keywords by domain relevance.

        Keeps keywords that are relevant to the specified domain.

        Args:
            keywords: Keywords to filter
            domain_terms: Domain-specific terms
            threshold: Relevance threshold (0-1)

        Returns:
            Filtered keywords
        """
        # Simple substring matching for now
        # In production, you'd use semantic similarity
        filtered = []

        for keyword in keywords:
            # Check if keyword contains or is contained in any domain term
            is_relevant = any(
                keyword in term or term in keyword
                for term in domain_terms
            )

            if is_relevant:
                filtered.append(keyword)

        # If too few keywords pass filter, return all
        if len(filtered) < len(keywords) * threshold:
            return keywords

        return filtered
