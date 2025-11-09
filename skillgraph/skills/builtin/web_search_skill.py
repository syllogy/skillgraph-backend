"""
Web Search Skill - Search the web intelligently

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""

import json
import asyncio
from typing import Any, Optional
from datetime import datetime, timedelta

from ..base import BaseSkill
from ...llm.base import BaseLLM
from ...guardrails.decorators import RateLimitGuardrail


class WebSearchSkill(BaseSkill):
    """
    Search the web and provide comprehensive answers.

    This is a SMART skill - it:
    - Uses LLM to understand what to search for
    - Calls WebSearchTool (dumb tool) with good queries
    - Returns structured results for direct frontend rendering
    """

    def __init__(self):
        """Initialize web search skill."""
        super().__init__(
            name="web_search",
            description="Search the web for current information and provide comprehensive answers",
            render_mode="skill_result",  # Direct rendering - frontend displays results directly
            render_type="search_results",  # Frontend component type
            cacheable=True,  # Cache search results
            cache_ttl_minutes=15,  # Cache for 15 minutes
            use_cases=[
                "Find current information not in LLM training data",
                "Research topics and get up-to-date facts",
                "Compare multiple sources of information",
                "Get news and recent developments"
            ],
            example_queries=[
                "What's the latest news about AI?",
                "How do I fix error X in Python?",
                "What are the top restaurants in Tokyo?",
                "Tell me about recent developments in climate tech"
            ],
            keywords=[
                "search", "google", "find", "look up", "research",
                "latest", "current", "recent", "news", "information",
                "what is", "how to", "tell me about"
            ]
        )

        # Add guardrails
        self.add_guardrail(RateLimitGuardrail(max_calls=50, window_seconds=3600))

    async def is_relevant(
        self,
        query: str,
        context: dict[str, Any],
        llm: Optional[BaseLLM] = None
    ) -> tuple[bool, float]:
        """
        Determine if query needs web search.

        Web search is relevant when:
        - User explicitly asks to search
        - Query is about current/recent events
        - Query needs factual, up-to-date information
        """
        query_lower = query.lower()

        # Explicit search keywords
        search_keywords = ["search", "google", "find", "look up", "research"]
        if any(keyword in query_lower for keyword in search_keywords):
            return True, 0.95

        # Current/recent information keywords
        current_keywords = ["latest", "current", "recent", "news", "today", "now", "2025"]
        if any(keyword in query_lower for keyword in current_keywords):
            return True, 0.85

        # Question patterns that often need search
        question_patterns = ["what is", "how to", "tell me about", "explain"]
        if any(pattern in query_lower for pattern in question_patterns):
            return True, 0.70

        return False, 0.0

    async def execute(
        self,
        query: str,
        context: dict[str, Any],
        llm: BaseLLM,
        tools: dict[str, Any]
    ) -> dict[str, Any]:
        """
        Execute web search.

        Steps:
        1. Use LLM to understand query and identify search needs
        2. Generate optimal search queries
        3. Call WebSearchTool to perform searches
        4. Use LLM to synthesize results into helpful answer
        """
        try:
            # Step 1: Understand query and generate search queries
            search_queries = await self._generate_search_queries(query, llm)

            if not search_queries:
                return {
                    "success": False,
                    "error": "Could not generate search queries from question"
                }

            # Step 2: Get web search tool
            web_search_tool = tools.get("web_search")
            if not web_search_tool:
                return {
                    "success": False,
                    "error": "Web search tool not available"
                }

            # Step 3: Perform searches IN PARALLEL
            search_queries_to_run = search_queries[:3]  # Max 3 searches
            print(f"[WebSearchSkill] Performing {len(search_queries_to_run)} parallel searches: {search_queries_to_run}")

            # Create parallel search tasks
            async def perform_search(search_query: str):
                """Helper function to perform a single search."""
                print(f"[WebSearchSkill] Searching: {search_query}")
                search_result = await web_search_tool.execute({
                    "query": search_query,
                    "max_results": 5,
                    "max_chars_per_result": 1000
                })
                if search_result["success"]:
                    return {
                        "query": search_query,
                        "results": search_result["result"]
                    }
                return None

            # Execute all searches in parallel
            search_tasks = [perform_search(query) for query in search_queries_to_run]
            search_results = await asyncio.gather(*search_tasks)

            # Filter out None results (failed searches)
            all_results = [result for result in search_results if result is not None]

            if not all_results:
                return {
                    "success": False,
                    "error": "No search results found"
                }

            # Step 4: Format results for direct frontend rendering
            # Generate cache key
            cache_key = f"web_search_{query.lower().replace(' ', '_')[:50]}"
            cached_at = datetime.utcnow()
            expires_at = cached_at + timedelta(minutes=self.cache_ttl_minutes)

            return {
                "success": True,
                "render_mode": self.render_mode,
                "render_type": self.render_type,
                "data": {
                    "query": query,
                    "search_queries": search_queries,
                    "results": all_results,
                    "num_results": sum(len(r["results"]) for r in all_results)
                },
                "cache_key": cache_key,
                "expires_at": expires_at.isoformat(),
                "metadata": {
                    "skill": "web_search",
                    "cached_at": cached_at.isoformat()
                }
            }

        except Exception as e:
            return {
                "success": False,
                "error": f"Web search skill failed: {str(e)}"
            }

    async def _generate_search_queries(
        self,
        query: str,
        llm: BaseLLM
    ) -> list[str]:
        """
        Use LLM to generate optimal search queries.

        Args:
            query: User's question
            llm: LLM instance

        Returns:
            List of search queries (1-3 queries)
        """
        # Get current date for time-sensitive queries
        current_date = datetime.utcnow().strftime("%B %d, %Y")  # e.g., "November 01, 2025"
        current_year = datetime.utcnow().year

        prompt = f"""
You are a search query expert. Generate 1-3 optimal search queries to answer this question.

**IMPORTANT CONTEXT:**
Today's date: {current_date}
Current year: {current_year}

Question: "{query}"

Guidelines:
- Generate specific, targeted search queries
- Use keywords that will find relevant results
- Break complex questions into multiple focused searches
- Keep queries concise (5-10 words)

**CRITICAL for PRODUCT/SHOPPING queries:**
- If user wants to BUY products or find best options, your goal is to find ACTUAL PRODUCTS on e-commerce sites
- Generate queries that will return:
  * Product listings with prices (e.g., "Philips Hue E27 price amazon.in")
  * Reviews and ratings (e.g., "best smart LED bulbs India 2025 reviews")
  * Product comparisons (e.g., "Wipro vs Syska smart bulb comparison")
- Include e-commerce site names: "amazon.in", "flipkart", "site:amazon.in"
- Include terms like: "buy", "price", "best", "top rated", "reviews {current_year}"
- Generate 2-3 diverse queries to cover different angles (price, reviews, comparisons)

**CRITICAL for time-sensitive queries:**
- If the question asks for "latest", "recent", "current", "new", "upcoming", or mentions events/news, include "{current_year}" in your search queries
- For event searches, use terms like "upcoming", "future", "{current_year}", or specific months/seasons
- For news/developments, include "{current_year}" or "latest" to avoid outdated results
- Avoid using past years (like 2022, 2023, 2024) unless the question specifically asks about them

Return JSON array of search queries:
["query1", "query2", "query3"]

Search queries:"""

        response = await llm.generate(
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,  # Slightly creative but focused
            max_tokens=150
        )

        print(f"[WebSearchSkill] Raw LLM response for query generation: {response.content}")

        try:
            # Try to extract JSON from response
            content = response.content.strip()

            # Find JSON array in the response (handle cases where LLM adds explanation)
            start_idx = content.find('[')
            end_idx = content.rfind(']')

            if start_idx != -1 and end_idx != -1:
                json_str = content[start_idx:end_idx + 1]
                search_queries = json.loads(json_str)

                if isinstance(search_queries, list) and len(search_queries) > 0:
                    # Flatten nested arrays (LLM sometimes returns [["q1", "q2"], ["q3"]])
                    queries = []
                    for item in search_queries:
                        if isinstance(item, str):
                            queries.append(item)
                        elif isinstance(item, list):
                            # Flatten nested list
                            queries.extend([q for q in item if isinstance(q, str)])

                    print(f"[WebSearchSkill] Generated {len(queries)} search queries: {queries}")
                    return queries
        except (json.JSONDecodeError, ValueError) as e:
            print(f"[WebSearchSkill] Failed to parse JSON from LLM response: {e}")
            # Fallback: use original query
            pass

        print(f"[WebSearchSkill] Falling back to original query: {query}")
        return [query]

    async def _synthesize_answer(
        self,
        query: str,
        search_results: list[dict[str, Any]],
        llm: BaseLLM
    ) -> str:
        """
        Synthesize search results into comprehensive answer.

        Args:
            query: Original user question
            search_results: Results from web searches
            llm: LLM instance

        Returns:
            Synthesized answer
        """
        # Format search results for LLM
        formatted_results = []
        for search in search_results:
            formatted_results.append(f"\nSearch: {search['query']}")
            for i, result in enumerate(search['results'][:3], 1):  # Top 3 per search
                formatted_results.append(f"\n{i}. {result['title']}")
                formatted_results.append(f"   URL: {result['url']}")
                if result['excerpts']:
                    formatted_results.append(f"   {result['excerpts'][0][:500]}")

        results_text = "\n".join(formatted_results)

        synthesis_prompt = f"""
Based on the following web search results, provide a comprehensive answer to the user's question.

Question: "{query}"

Search Results:
{results_text}

Instructions:
- Synthesize information from multiple sources
- Provide accurate, factual information
- Include relevant details and context
- Cite sources when making specific claims
- If information is conflicting, mention it
- Be concise but thorough

Answer:"""

        response = await llm.generate(
            messages=[{"role": "user", "content": synthesis_prompt}],
            temperature=0.7,
            max_tokens=800
        )

        return response.content
