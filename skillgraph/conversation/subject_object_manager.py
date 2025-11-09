"""
Subject-Object Manager - Revolutionary memory architecture

Subject: User's intent, goals, constraints (accumulates over conversation)
Object: What's currently being discussed (changes frequently)

This eliminates the need for complex RAG and provides intelligent state management.

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""
from typing import Optional
from uuid import UUID
import json
import hashlib
import logging

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, update
from sqlalchemy.dialects.postgresql import insert

from ..llm.base import BaseLLM
from ..database.models import ConversationState

# Configure logger
logger = logging.getLogger(__name__)


class SubjectObjectManager:
    """
    Manages Subject-Object state with sync semantic analysis.

    Subject: Accumulates user intent, preferences, constraints
    Object: Current focus with cached skill pipeline data

    Uses Utility LLM (200ms) for semantic analysis - fast enough for sync execution.
    """

    def __init__(self, db_session: AsyncSession, utility_llm: BaseLLM, gamma_llm: Optional[BaseLLM] = None):
        """
        Args:
            db_session: Database session
            utility_llm: Fast LLM for semantic analysis (Llama-3-8B via Together AI)
            gamma_llm: Fallback LLM if utility_llm fails (also Llama-3-8B)
        """
        self.db = db_session
        self.utility_llm = utility_llm
        self.gamma_llm = gamma_llm or utility_llm  # Fallback to same if not provided

    async def analyze_and_update(
        self,
        conversation_id: UUID,
        user_message: str,
        context: Optional[dict] = None,
    ) -> tuple[dict, dict]:
        """
        Analyze user message and update Subject-Object state.

        Flow:
        1. Load current Subject-Object state
        2. Use Utility LLM to analyze message (sync, ~200ms)
        3. Update Subject (accumulate intent/constraints)
        4. Update or switch Object (current focus)
        5. Save to database
        6. Return (subject, object) for use in conversation

        Args:
            conversation_id: Conversation UUID
            user_message: User's message to analyze
            context: Optional additional context

        Returns:
            Tuple of (subject_dict, object_dict)
        """
        # 1. Load current state
        current_state = await self._load_state(conversation_id)
        current_subject = current_state.get("subject", {})
        current_object = current_state.get("current_object", {})
        object_history = current_state.get("object_history", [])

        # 2. Semantic analysis with Utility LLM (with fallback to Gamma)
        try:
            logger.info(f"[SUBJECT_OBJECT] Analyzing message with Utility LLM")
            analysis = await self._analyze_message(
                user_message, current_subject, current_object, context
            )
            logger.info(f"[SUBJECT_OBJECT] ✓ Analysis complete with Utility LLM")
        except Exception as e:
            logger.error(f"[SUBJECT_OBJECT] ✗ Utility LLM failed: {e}")
            logger.info(f"[SUBJECT_OBJECT] Falling back to Gamma LLM")
            try:
                # Fallback to Gamma LLM
                analysis = await self._analyze_message(
                    user_message, current_subject, current_object, context, use_fallback=True
                )
                logger.info(f"[SUBJECT_OBJECT] ✓ Analysis complete with Gamma LLM (fallback)")
            except Exception as fallback_error:
                logger.error(f"[SUBJECT_OBJECT] ✗ Gamma LLM also failed: {fallback_error}")
                # Final fallback: Return current state unchanged
                logger.warning(f"[SUBJECT_OBJECT] Using previous state (no analysis)")
                return current_subject, current_object

        # 3. Update Subject (accumulative)
        updated_subject = self._update_subject(current_subject, analysis)

        # 4. Update or switch Object
        updated_object, object_switched = self._update_object(
            current_object, analysis, object_history
        )

        # If object switched, archive old object to history
        if object_switched and current_object.get("type"):
            object_history.append(current_object)
            # Keep only last 10 objects
            object_history = object_history[-10:]

        # 5. Save to database
        await self._save_state(
            conversation_id, updated_subject, updated_object, object_history
        )

        return updated_subject, updated_object

    async def get_state(self, conversation_id: UUID) -> tuple[dict, dict]:
        """
        Get current Subject-Object state.

        Returns:
            Tuple of (subject, object)
        """
        state = await self._load_state(conversation_id)
        return state.get("subject", {}), state.get("current_object", {})

    async def update_object_data(
        self, conversation_id: UUID, skill_data: dict
    ) -> None:
        """
        Update Object with skill pipeline data for caching.

        When a skill executes, it stores its full pipeline data in object.data.
        This prevents re-execution if the same object is referenced again.

        Args:
            conversation_id: Conversation UUID
            skill_data: Skill execution results to cache
        """
        state = await self._load_state(conversation_id)
        current_object = state.get("current_object", {})

        # Merge skill data into object.data
        if "data" not in current_object:
            current_object["data"] = {}
        current_object["data"].update(skill_data)

        await self.db.execute(
            update(ConversationState)
            .where(ConversationState.conversation_id == conversation_id)
            .values(current_object=current_object)
        )
        await self.db.commit()

    def compute_state_hash(self, subject: dict, obj: dict) -> tuple[str, str]:
        """
        Compute MD5 hashes for Subject and Object.

        Used by CacheManager to detect state changes.

        Returns:
            Tuple of (subject_hash, object_hash)
        """
        subject_hash = hashlib.md5(
            json.dumps(subject, sort_keys=True).encode()
        ).hexdigest()
        object_hash = hashlib.md5(
            json.dumps(obj, sort_keys=True).encode()
        ).hexdigest()
        return subject_hash, object_hash

    async def _analyze_message(
        self,
        user_message: str,
        current_subject: dict,
        current_object: dict,
        context: Optional[dict],
        use_fallback: bool = False,
    ) -> dict:
        """
        Use Utility LLM to analyze message and extract:
        - Intent updates (new goals, constraints, preferences)
        - Object type and attributes (what's being discussed)
        - Whether object switched or updated

        This runs SYNC because Utility LLM is fast (~200ms).

        Args:
            use_fallback: If True, use gamma_llm instead of utility_llm
        """
        analysis_prompt = f"""Analyze this user message and extract semantic meaning.

Current Subject (user's accumulated intent/preferences):
{json.dumps(current_subject, indent=2)}

Current Object (what's being discussed):
{json.dumps(current_object, indent=2)}

User Message: "{user_message}"

Extract:
1. Intent updates - New goals, constraints, or preferences to add to Subject
2. Object info - Type and attributes of what's being discussed
3. Object action - "continue" (same object), "switch" (new object), or "none" (no object)

CRITICAL: Return ONLY valid JSON, no explanations or extra text.

Return JSON:
{{
  "intent_updates": {{"goals": [...], "constraints": [...], "preferences": [...]}},
  "object_info": {{"type": "...", "attributes": {{}}}},
  "object_action": "continue|switch|none"
}}

JSON Output (no explanation):"""

        # Select LLM based on fallback flag
        llm_to_use = self.gamma_llm if use_fallback else self.utility_llm
        llm_name = "Gamma LLM" if use_fallback else "Utility LLM"

        logger.info(f"[SUBJ_OBJ] Analyzing message with {llm_name} ({llm_to_use.model})")
        logger.info(f"[SUBJ_OBJ]   User message: {user_message}")
        logger.info(f"[SUBJ_OBJ]   === SENDING ANALYSIS PROMPT TO {llm_name} ===")
        logger.info(f"[SUBJ_OBJ]   {analysis_prompt[:500]}...")
        logger.info(f"[SUBJ_OBJ]   === END ANALYSIS PROMPT ===")

        messages = [{"role": "user", "content": analysis_prompt}]
        response = await llm_to_use.generate(messages, temperature=0.1)

        logger.info(f"[SUBJ_OBJ]   Raw {llm_name} response: {response.content}")

        try:
            # Parse JSON from LLM response
            content = response.content.strip()

            # Handle markdown code blocks
            if content.startswith("```"):
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:]

            # Extract only JSON part (find first { to last })
            first_brace = content.find('{')
            last_brace = content.rfind('}')

            if first_brace != -1 and last_brace != -1:
                content = content[first_brace:last_brace+1]

            analysis = json.loads(content.strip())
            logger.info(f"[SUBJ_OBJ]   ✓ Parsed analysis: {json.dumps(analysis, indent=2)}")
            logger.info(f"[SUBJ_OBJ]   📍 Object detected: {analysis.get('object_info', {})}")
            logger.info(f"[SUBJ_OBJ]   🎯 Intent updates: {analysis.get('intent_updates', {})}")
        except json.JSONDecodeError as e:
            # Fallback if LLM returns invalid JSON
            logger.error(f"[SUBJ_OBJ]   ✗ Failed to parse JSON from Utility LLM: {e}")
            analysis = {
                "intent_updates": {"goals": [], "constraints": [], "preferences": []},
                "object_info": {"type": None, "attributes": {}},
                "object_action": "none",
            }

        return analysis

    def _update_subject(self, current_subject: dict, analysis: dict) -> dict:
        """
        Update Subject by accumulating intent updates.

        Subject structure:
        {
          "goals": ["find running shoes", "under $100"],
          "constraints": ["size 10", "blue color"],
          "preferences": ["Nike brand", "lightweight"]
        }
        """
        updated_subject = {
            "goals": current_subject.get("goals", []),
            "constraints": current_subject.get("constraints", []),
            "preferences": current_subject.get("preferences", []),
        }

        # Accumulate new intent
        intent_updates = analysis.get("intent_updates", {})
        for key in ["goals", "constraints", "preferences"]:
            new_items = intent_updates.get(key, [])
            updated_subject[key].extend(new_items)
            # Remove duplicates while preserving order
            updated_subject[key] = list(dict.fromkeys(updated_subject[key]))

        return updated_subject

    def _update_object(
        self, current_object: dict, analysis: dict, object_history: list
    ) -> tuple[dict, bool]:
        """
        Update or switch Object based on analysis.

        Object structure:
        {
          "type": "product",  # or "customer", "report", etc.
          "attributes": {"name": "Nike Air Max", "price": 89.99},
          "data": {}  # Cached skill pipeline data
        }

        Returns:
            Tuple of (updated_object, object_switched)
        """
        object_action = analysis.get("object_action", "none")
        object_info = analysis.get("object_info", {})

        if object_action == "switch":
            # Switch to new object
            new_object = {
                "type": object_info.get("type"),
                "attributes": object_info.get("attributes", {}),
                "data": {},  # Fresh object, no cached data
            }
            return new_object, True

        elif object_action == "continue":
            # Update existing object attributes
            if "attributes" not in current_object:
                current_object["attributes"] = {}
            current_object["attributes"].update(object_info.get("attributes", {}))
            return current_object, False

        else:  # "none"
            # No object being discussed (ensure it has proper structure)
            if not current_object:
                current_object = {}
            return current_object, False

    async def _load_state(self, conversation_id: UUID) -> dict:
        """Load Subject-Object state from database."""
        result = await self.db.execute(
            select(ConversationState).where(
                ConversationState.conversation_id == conversation_id
            )
        )
        state = result.scalar_one_or_none()

        if state:
            return {
                "subject": state.subject or {},
                "current_object": state.current_object or {},
                "object_history": state.object_history or [],
            }
        else:
            # Initialize empty state
            return {"subject": {}, "current_object": {}, "object_history": []}

    async def _save_state(
        self,
        conversation_id: UUID,
        subject: dict,
        current_object: dict,
        object_history: list,
    ) -> None:
        """Save Subject-Object state to database."""
        await self.db.execute(
            insert(ConversationState)
            .values(
                conversation_id=conversation_id,
                subject=subject,
                current_object=current_object,
                object_history=object_history,
            )
            .on_conflict_do_update(
                index_elements=["conversation_id"],
                set_={
                    "subject": subject,
                    "current_object": current_object,
                    "object_history": object_history,
                },
            )
        )
        await self.db.commit()
