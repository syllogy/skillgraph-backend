"""
Skillgraph Documentation Skill - Interactive RAG-based Q&A

This is an interactive skill that helps users learn about skillgraph by
answering questions from the documentation. It enters skill mode and maintains
multi-turn conversation with full docs cached in ALPHA model.

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""
import logging
from pathlib import Path
from typing import Dict, List, Any

from ..interactive_skill import InteractiveSkill
from ...llm.llm_router import ComplexityLevel

logger = logging.getLogger(__name__)

# Paths to documentation
DOCS_DIR = Path(__file__).parent.parent.parent.parent / "docs"
README_PATH = Path(__file__).parent.parent.parent.parent / "README.md"


class SkillgraphDocsSkill(InteractiveSkill):
    """Interactive skill for answering skillgraph documentation questions."""

    def __init__(self):
        super().__init__(
            name="skillgraph_docs",
            description="Answer questions about skillgraph framework including setup, creating skills, using tools, frontend integration, and architecture",
            max_turns=20,  # Allow up to 20 questions in one session
            render_type="skillgraph",  # Custom frontend renderer
            keywords=["skillgraph"],  # ONLY trigger on "skillgraph" keyword
            use_cases=[
                "Learn how to setup skillgraph locally",
                "Understand how to create custom skills",
                "Get help with skillgraph architecture",
                "Learn about frontend integration"
            ],
            example_queries=[
                "how do i setup skillgraph locally?",
                "how do i create a skill in skillgraph?",
                "what is skillgraph's architecture?",
                "how does skillgraph caching work?"
            ]
        )
        self._docs_content = None

    def _load_all_docs(self) -> str:
        """Load all documentation files into a single cached string."""
        if self._docs_content is not None:
            return self._docs_content

        logger.info("[SKILLGRAPH_DOCS] Loading all documentation files...")

        docs_content = "# SKILLGRAPH DOCUMENTATION\n\n"
        docs_content += "=" * 80 + "\n\n"

        # Load README.md
        if README_PATH.exists():
            try:
                with open(README_PATH, "r", encoding="utf-8") as f:
                    readme = f.read()
                docs_content += f"## FILE: README.md\n\n{readme}\n\n"
                docs_content += "=" * 80 + "\n\n"
            except Exception as e:
                logger.warning(f"[SKILLGRAPH_DOCS] Failed to load README.md: {e}")

        # Load all docs/*.md files
        if DOCS_DIR.exists():
            for md_file in sorted(DOCS_DIR.glob("*.md")):
                try:
                    with open(md_file, "r", encoding="utf-8") as f:
                        content = f.read()
                    docs_content += f"## FILE: docs/{md_file.name}\n\n{content}\n\n"
                    docs_content += "=" * 80 + "\n\n"
                except Exception as e:
                    logger.warning(f"[SKILLGRAPH_DOCS] Failed to load {md_file}: {e}")

        self._docs_content = docs_content
        logger.info(f"[SKILLGRAPH_DOCS] Loaded {len(docs_content)} characters of documentation")

        return docs_content

    async def should_enter_skill_mode(
        self,
        query: str,
        context: Dict[str, Any]
    ) -> bool:
        """
        Only enter skill mode if query explicitly mentions 'skillgraph'.

        This prevents false positives like "how do i get better?"
        which would otherwise trigger due to "how do i" keyword.
        """
        query_lower = query.lower()

        # MUST contain "skillgraph" to enter skill mode
        if "skillgraph" not in query_lower:
            return False

        logger.info(f"[SKILLGRAPH_DOCS] Skill mode triggered - query mentions 'skillgraph'")
        return True

    async def initialize_session(
        self,
        query: str,
        context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Initialize documentation session and answer the FIRST question.

        The user has already asked their first question (query parameter).
        We need to:
        1. Load all docs into ALPHA model cache
        2. Answer the first question immediately
        3. Set up multi-turn session
        """
        logger.info(f"[SKILLGRAPH_DOCS] Initializing session with first question: {query}")

        # Load all documentation (cached for entire session)
        docs_content = self._load_all_docs()

        # Initialize session state (will be returned and managed by framework)
        initial_state = {
            "conversation_history": [],
            "questions_asked": 0,
            "docs_loaded": True
        }

        # Get LLM client from context
        llm_client = context.get("llm_client")
        if not llm_client:
            return {
                "success": False,
                "error": "LLM client not available",
                "continue_session": False,
                "state": initial_state
            }

        # Build messages for FIRST question with cache control
        messages = [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": """You are a skillgraph documentation assistant.

You have access to the complete skillgraph documentation below. Use it to answer questions accurately and helpfully.

When answering:
- Be concise but thorough
- Include code examples when relevant
- Cite which documentation file the information comes from
- If something isn't in the docs, say so
- Use lowercase text throughout (matching skillgraph style)

COMPLETE DOCUMENTATION:

"""
                    },
                    {
                        "type": "text",
                        "text": docs_content,
                        "cache_control": {"type": "ephemeral"}  # ← CACHE THIS!
                    },
                    {
                        "type": "text",
                        "text": "\n\nNow answer the user's question based on the documentation above."
                    }
                ]
            },
            {
                "role": "user",
                "content": query  # ← FIRST question here!
            }
        ]

        # Call LLM with caching - ALWAYS use BETA/Haiku to maintain cache consistency
        try:
            # Get Beta LLM directly (Haiku) to avoid complexity classification
            beta_llm = llm_client.route(complexity="medium")

            # Build tracking context for token tracking
            tracking_context = {
                "user_id": str(context.get("user_id")),
                "conversation_id": str(context.get("conversation_id")),
                "message_id": str(context.get("message_id"))
            }

            response = await beta_llm.generate(
                messages=messages,
                temperature=0.3,
                max_tokens=2048,
                tracking_context=tracking_context
            )
            complexity = "medium"  # Fixed - always use Haiku for docs

            # Extract content from LLMResponse object
            answer = response.content if hasattr(response, 'content') else str(response)

            # Save to session history
            initial_state["conversation_history"] = [
                {"role": "user", "content": query},
                {"role": "assistant", "content": answer}
            ]
            initial_state["questions_asked"] = 1

            logger.info(f"[SKILLGRAPH_DOCS] First question answered ({len(answer)} chars)")

            return {
                "success": True,
                "continue_session": True,  # Stay in skill mode
                "response": answer,
                "render_type": "skillgraph",
                "state": initial_state,  # Return state for framework to manage
                "data": {
                    "message": answer,
                    "in_session": True,
                    "questions_answered": 1,
                    "hint": "ask more questions about skillgraph, or say 'done' to exit"
                },
                "metadata": {
                    "skill": "skillgraph_docs",
                    "question": query,
                    "docs_cached": True
                }
            }

        except Exception as e:
            logger.error(f"[SKILLGRAPH_DOCS] Failed to answer first question: {e}", exc_info=True)
            return {
                "success": False,
                "error": f"Failed to answer: {str(e)}",
                "continue_session": False
            }

    async def handle_turn(
        self,
        user_input: str,
        state: Dict[str, Any],
        context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Handle follow-up questions in skill mode.

        This is called for the 2nd, 3rd, 4th... questions.
        The skill maintains conversation history and docs remain cached.
        """
        logger.info(f"[SKILLGRAPH_DOCS] Processing follow-up question: {user_input}")

        # Check for exit phrases
        exit_phrases = ["done", "thanks", "thank you", "that's all", "exit", "quit", "bye"]
        if any(phrase in user_input.lower().strip() for phrase in exit_phrases):
            logger.info("[SKILLGRAPH_DOCS] User requested exit")
            return {
                "success": True,
                "continue_session": False,
                "response": "you're welcome! feel free to ask about skillgraph anytime.",
                "data": {
                    "message": "you're welcome! feel free to ask about skillgraph anytime.",
                    "in_session": False,
                    "questions_answered": state.get("questions_asked", 0)
                }
            }

        # Get LLM client
        llm_client = context.get("llm_client")
        if not llm_client:
            return {
                "success": False,
                "error": "LLM client not available",
                "continue_session": False
            }

        # Load docs (will use cached version)
        docs_content = self._load_all_docs()

        # Build messages with conversation history and cache control
        messages = [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": """You are a skillgraph documentation assistant.

You have access to the complete skillgraph documentation below. Use it to answer questions accurately and helpfully.

When answering:
- Be concise but thorough
- Include code examples when relevant
- Cite which documentation file the information comes from
- If something isn't in the docs, say so
- Use lowercase text throughout (matching skillgraph style)

COMPLETE DOCUMENTATION:

"""
                    },
                    {
                        "type": "text",
                        "text": docs_content,
                        "cache_control": {"type": "ephemeral"}  # ← CACHE THIS!
                    },
                    {
                        "type": "text",
                        "text": "\n\nNow answer the user's question based on the documentation above."
                    }
                ]
            }
        ]

        # Add recent conversation history (last 8 messages = 4 exchanges)
        history = state.get("conversation_history", [])
        for msg in history[-8:]:
            messages.append(msg)

        # Add current question
        messages.append({"role": "user", "content": user_input})

        # Call LLM (docs still cached!) - ALWAYS use BETA/Haiku to maintain cache
        try:
            # Get Beta LLM directly (Haiku) to avoid complexity classification
            beta_llm = llm_client.route(complexity="medium")

            # Build tracking context for token tracking
            tracking_context = {
                "user_id": str(context.get("user_id")),
                "conversation_id": str(context.get("conversation_id")),
                "message_id": str(context.get("message_id"))
            }

            response = await beta_llm.generate(
                messages=messages,
                temperature=0.3,
                max_tokens=2048,
                tracking_context=tracking_context
            )
            complexity = "medium"  # Fixed - always use Haiku for docs

            # Extract content from LLMResponse object
            answer = response.content if hasattr(response, 'content') else str(response)

            # Update session history (ensure conversation_history exists)
            if "conversation_history" not in state:
                state["conversation_history"] = []

            state["conversation_history"].extend([
                {"role": "user", "content": user_input},
                {"role": "assistant", "content": answer}
            ])
            state["questions_asked"] = state.get("questions_asked", 0) + 1

            logger.info(f"[SKILLGRAPH_DOCS] Follow-up answered ({len(answer)} chars)")

            return {
                "success": True,
                "continue_session": True,
                "response": answer,
                "render_type": "skillgraph",
                "state": state,  # Return updated state
                "data": {
                    "message": answer,
                    "in_session": True,
                    "questions_answered": state["questions_asked"]
                },
                "metadata": {
                    "skill": "skillgraph_docs",
                    "question": user_input
                }
            }

        except Exception as e:
            logger.error(f"[SKILLGRAPH_DOCS] Failed to answer follow-up: {e}", exc_info=True)
            return {
                "success": False,
                "error": f"Failed to answer: {str(e)}",
                "continue_session": True  # Keep session open on error
            }

    async def handle_error(
        self,
        error: Exception,
        state: Dict[str, Any],
        context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Handle errors gracefully."""
        logger.error(f"[SKILLGRAPH_DOCS] Error in session: {error}")

        return {
            "success": False,
            "continue_session": False,
            "response": "sorry, i encountered an error with the documentation system. please try again later.",
            "data": {
                "message": "sorry, i encountered an error. please try again later.",
                "in_session": False
            }
        }
