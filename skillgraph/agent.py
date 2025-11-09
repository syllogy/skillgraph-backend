"""
skillgraph Agent - Main agent orchestrator

The central agent class that orchestrates all skillgraph components:
- LLM routing (alpha/beta/gamma/utility)
- Skill selection and execution
- Conversation management
- Caching and optimization
- Learning and reflexion
- Feedback collection

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""
from typing import Optional, Dict, Any, AsyncGenerator, List
from uuid import UUID
import uuid
import os
import asyncio
import json
import logging
from datetime import datetime

from sqlalchemy.ext.asyncio import AsyncSession

# Configure logger
logger = logging.getLogger(__name__)

from .config.models import AgentConfig
from .llm.factory import LLMFactory
from .llm.base import BaseLLM, LLMMessage
from .skills.router import HybridSkillRouter
from .skills.registry import SkillRegistry
from .tools.registry import ToolRegistry
from .conversation.conversation_manager import ConversationManager
from .conversation.thread_manager import ThreadManager
from .conversation.message_batcher import MessageBatcher
from .conversation.message_indexer import MessageIndexer
from .conversation.strategy_selector import StrategySelector
from .conversation.summarizer import ConversationSummarizer
from .cache.prompt_cache import PromptCache
from .cache.redis_cache import RedisConversationCache
from .cache.skill_result_cache import SkillResultCache
from .database.connection import get_db_session
from .database.redis_manager import redis_manager


def _to_camel_case(snake_str: str) -> str:
    """Convert snake_case to camelCase."""
    components = snake_str.split('_')
    return components[0] + ''.join(x.title() for x in components[1:])


def _message_to_frontend_dict(msg_obj) -> dict:
    """
    Convert message dataclass to frontend-compatible dict with camelCase keys.

    Python dataclasses use snake_case, but frontend JavaScript expects camelCase.
    """
    result = {}
    for key, value in msg_obj.__dict__.items():
        camel_key = _to_camel_case(key)
        result[camel_key] = value
    return result


class Agent:
    """
    skillgraph Agent - Production-ready AI agent with skills-based architecture.

    Features:
    - Multi-LLM support with complexity-based routing
    - Skills-based architecture (not tool-calling)
    - Conversation intelligence with Subject-Object memory
    - Token optimization via caching (5-10x cheaper)
    - Continuous learning from feedback
    - Selective reflexion for quality assurance
    - Full observability (metrics, logging)

    Usage:
        ```python
        agent = Agent(config_path="agent.config.yml")
        await agent.initialize()

        # Single response
        response = await agent.chat(
            user_id="user_123",
            message="Why are my sales down?",
            conversation_id=None,  # Create new conversation
        )

        # Streaming response
        async for chunk in agent.stream(
            user_id="user_123",
            message="Analyze Q4 revenue trends",
            conversation_id=conv_id,
        ):
            print(chunk, end="", flush=True)
        ```
    """

    def __init__(self, config: Optional[AgentConfig] = None, config_path: Optional[str] = None):
        """
        Initialize skillgraph Agent.

        Args:
            config: AgentConfig object (takes precedence over config_path)
            config_path: Path to YAML config file

        Raises:
            ValueError: If neither config nor config_path provided
        """
        if config is None and config_path is None:
            raise ValueError("Must provide either 'config' or 'config_path'")

        # Load configuration
        if config:
            self.config = config
        else:
            from .config.loader import load_config
            self.config = load_config(config_path)

        # Core components (initialized in initialize())
        self.db_session: Optional[AsyncSession] = None
        self.primary_llm: Optional[BaseLLM] = None
        self.utility_llm: Optional[BaseLLM] = None
        self.embedding_llm: Optional[BaseLLM] = None
        self.skill_router: Optional[HybridSkillRouter] = None
        self.skill_registry: Optional[SkillRegistry] = None
        self.tool_registry: Optional[ToolRegistry] = None
        self.conversation_manager: Optional[ConversationManager] = None
        self.prompt_cache: Optional[PromptCache] = None
        self.redis_cache: Optional[RedisConversationCache] = None
        self.skill_result_cache: Optional[SkillResultCache] = None
        self.message_batcher: Optional[MessageBatcher] = None

        # Phase 6 systems
        self.llm_router: Optional[Any] = None  # LLMRouter
        self.learning_engine: Optional[Any] = None  # SkillLearningEngine
        self.reflexion_system: Optional[Any] = None  # ReflexionSystem
        self.feedback_manager: Optional[Any] = None  # FeedbackManager

        # Utility / indexers / enhancers
        self.message_indexer: Optional[MessageIndexer] = None  # Message indexing with vectors
        self.strategy_selector: Optional[StrategySelector] = None  # Conversation strategy
        self.conversation_summarizer: Optional[ConversationSummarizer] = None  # Beta model summarizer

        # Message managers
        self.message_planner: Optional[Any] = None  # MessagePlanner
        self.skill_cache_manager: Optional[Any] = None  # SkillCacheManager
        self.llm_tier_selector: Optional[Any] = None  # LLMTierSelector

        self._initialized = False

    async def initialize(self) -> None:
        """
        Initialize agent and all components.

        Initialization Flow:
        1. Connect to database and Redis
        2. Initialize LLMs (primary, utility, embedding)
        3. Load skills and tools
        4. Warm caches (skill definitions, embeddings)
        5. Initialize routers and managers
        6. Ready to serve requests

        Call this once before using the agent.
        """
        if self._initialized:
            return

        # 1. Connect to database and Redis
        self.db_session = await get_db_session()
        await redis_manager.connect()

        # 2. Initialize LLMs
        llm_factory = LLMFactory(self.config, db_session=self.db_session)
        self.primary_llm = llm_factory.create_llm("primary")
        self.utility_llm = llm_factory.create_llm("utility")

        # For embedding, we'll use a simple OpenAI client
        # (Embeddings are typically handled differently than chat models)
        embedding_api_key = os.getenv("API_KEY_OPENAI")
        if embedding_api_key:
            from .llm.openai_client import OpenAILLM
            self.embedding_llm = OpenAILLM(
                model="text-embedding-3-small",
                api_key=embedding_api_key,
            )
        else:
            # Fall back to utility LLM if no OpenAI key
            self.embedding_llm = self.utility_llm

        # 3. Load tools
        self.tool_registry = ToolRegistry()
        await self.tool_registry.load_builtin_tools()

        # 4. Load skills
        self.skill_registry = SkillRegistry()
        await self.skill_registry.load_builtin_skills()
        await self.skill_registry.load_custom_skills()

        # 4.5 Initialize content safety guardrail (if enabled)
        self.content_safety_guardrail: Optional[Any] = None
        if self.config.content_safety.enabled:
            from .guardrails.content_safety import ContentSafetyGuardrail
            self.content_safety_guardrail = ContentSafetyGuardrail(
                use_openai_moderation=self.config.content_safety.use_openai_moderation,
                openai_api_key=self.config.content_safety.openai_api_key,
                custom_blocklist=self.config.content_safety.custom_blocklist,
                fail_open=self.config.content_safety.fail_open
            )
            logger.info("[Agent] Content safety guardrail initialized")

            # Apply to all skills if configured
            if self.config.content_safety.apply_to_all_skills:
                for skill in self.skill_registry.get_all():
                    skill.add_guardrail(self.content_safety_guardrail)
                logger.info(f"[Agent] Applied content safety to {len(self.skill_registry.get_all())} skills")

        # 5. Initialize skill router with vector embeddings
        self.skill_router = HybridSkillRouter(
            skill_registry=self.skill_registry,
            llm=self.utility_llm,
            embedding_model_name="all-MiniLM-L6-v2",  # 384 dims, same as message indexer
        )

        # 5. Initialize caches
        self.prompt_cache = PromptCache(redis_manager)
        self.redis_cache = RedisConversationCache(redis_manager)
        self.skill_result_cache = SkillResultCache(redis_manager)

        # Warm skill definition cache
        skills = self.skill_registry.get_all()
        skill_defs = [
            {
                "id": skill.name,
                "name": skill.name,
                "description": skill.description,
                "use_cases": getattr(skill, "use_cases", []),
            }
            for skill in skills
        ]
        await self.prompt_cache.warm_cache(
            skills=skill_defs,
            tools=[],  # Tools will be added in Phase 7
            system_prompt=self._get_system_prompt(),
        )

        # 6. Initialize LLM Router for complexity-based routing
        from .llm.router import LLMRouter
        self.llm_router = LLMRouter(self.config, self.db_session)
        logger.info("[Agent] LLM Router initialized for complexity-based routing (with token tracking)")

        # 7. Initialize PRD-aligned components FIRST (needed by ConversationManager)
        logger.info("[Agent] Initializing PRD-aligned components...")

        # Message indexer with vector embeddings
        from .conversation.message_indexer import MessageIndexer
        self.message_indexer = MessageIndexer(
            utility_llm=self.utility_llm,
            embedding_model_name="all-MiniLM-L6-v2"  # 384 dims, fast, local
        )
        logger.info("[Agent]   ✓ Message indexer initialized (vector embeddings + metadata)")

        # Conversation strategy selector
        from .conversation.strategy_selector import StrategySelector
        self.strategy_selector = StrategySelector(
            utility_llm=self.utility_llm
        )
        logger.info("[Agent]   ✓ Strategy selector initialized (detailed/lightweight)")

        # Conversation summarizer (using beta model)
        llm_factory = LLMFactory(self.config, db_session=self.db_session)
        beta_llm = llm_factory.create_llm("beta")
        from .conversation.summarizer import ConversationSummarizer
        self.conversation_summarizer = ConversationSummarizer(
            db_session=self.db_session,
            beta_llm=beta_llm
        )
        logger.info("[Agent]   ✓ Conversation summarizer initialized (beta model)")

        logger.info("[Agent] All PRD components initialized successfully!")

        # Initialize multi-message streaming components
        logger.info("[Agent] Initializing multi-message streaming components...")

        from .conversation.message_planner import MessagePlanner
        self.message_planner = MessagePlanner(
            utility_llm=self.utility_llm,
            skill_registry=self.skill_registry
        )
        logger.info("[Agent]   ✓ Message planner initialized (intent decomposition with dynamic skills)")

        from .conversation.skill_cache_manager import SkillCacheManager
        self.skill_cache_manager = SkillCacheManager(utility_llm=self.utility_llm)
        logger.info("[Agent]   ✓ Skill cache manager initialized (smart caching)")

        from .conversation.llm_tier_selector import LLMTierSelector
        self.llm_tier_selector = LLMTierSelector(utility_llm=self.utility_llm)
        logger.info("[Agent]   ✓ LLM tier selector initialized (alpha/beta routing)")

        logger.info("[Agent] Multi-message streaming components ready!")

        # 8. Initialize conversation manager
        # TODO: Make timezone configurable via config
        timezone = "Asia/Kolkata"  # Indian Standard Time
        self.conversation_manager = ConversationManager(
            db_session=self.db_session,
            primary_llm=self.primary_llm,
            utility_llm=self.utility_llm,
            skill_router=self.skill_router,
            llm_router=self.llm_router,
            timezone=timezone,
            strategy_selector=self.strategy_selector,
            conversation_summarizer=self.conversation_summarizer,
            message_indexer=self.message_indexer,
            redis_cache=self.redis_cache,  # Pass Redis cache for fast retrieval
        )

        # 8. Initialize Phase 6 components
        from .learning.learning import SkillLearningEngine
        from .learning.reflexion import ReflexionSystem
        from .feedback.feedback import FeedbackManager

        self.learning_engine = SkillLearningEngine(
            db_session=self.db_session,
            skill_registry=self.skill_registry,
            llm=self.utility_llm
        )

        self.reflexion_system = ReflexionSystem(
            db_session=self.db_session,
            llm=self.primary_llm,  # Use primary LLM for critique/improvement
            utility_llm=self.utility_llm,  # Use utility LLM for decisions
            max_attempts=3
        )

        self.feedback_manager = FeedbackManager(
            db_session=self.db_session
        )

        print("[Agent] Phase 6 systems initialized: Learning, Reflexion, Feedback")

        # 9. Initialize message batcher for natural conversation flow
        self.message_batcher = MessageBatcher(
            debounce_seconds=0.0,  # Wait 4s for user to finish thought
            max_batch_size=10,     # Max 10 messages in a batch
            max_batch_age=10.0     # Force process after 10s
        )
        logger.info("[Agent] Message batcher initialized for natural conversation flow")

        self._initialized = True

    async def chat(
        self,
        user_id: str,
        message: str,
        conversation_id: Optional[UUID] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Process user message and return complete response.

        Single-shot response (non-streaming).

        Args:
            user_id: User ID
            message: User message
            conversation_id: Optional conversation ID (None = new conversation)
            context: Optional additional context

        Returns:
            Response dict with:
            {
                "conversation_id": UUID,
                "message_id": UUID,
                "content": str,
                "skills_used": List[str],
                "metadata": Dict[str, Any]
            }

        Raises:
            RuntimeError: If agent not initialized
        """
        if not self._initialized:
            raise RuntimeError("Agent not initialized. Call initialize() first.")

        logger.info(f"=" * 80)
        logger.info(f"[AGENT] Processing message from user_id={user_id}")
        logger.info(f"[AGENT] Message: {message[:100]}{'...' if len(message) > 100 else ''}")
        logger.info(f"[AGENT] Conversation ID: {conversation_id or 'NEW'}")
        logger.info(f"[AGENT] Context: {context}")
        logger.info(f"=" * 80)

        # Content safety check (if enabled)
        if self.content_safety_guardrail:
            safety_context = {
                "query": message,
                "user_id": user_id,
                "conversation_id": str(conversation_id) if conversation_id else None,
            }
            passed, error_message = await self.content_safety_guardrail.check(safety_context)
            if not passed:
                logger.warning(f"[AGENT] Content safety check failed: {error_message}")
                return {
                    "conversation_id": conversation_id,
                    "message_id": None,
                    "content": "I cannot process this request as it violates our content policy.",
                    "skills_used": [],
                    "metadata": {
                        "safety_violation": True,
                        "error": error_message
                    }
                }

        # Create conversation if needed
        if conversation_id is None:
            logger.info(f"[AGENT] Creating new conversation for user_id={user_id}")
            conversation_id = await self.conversation_manager.create_conversation(
                user_id=user_id,
                title=message[:50],  # Use first 50 chars as title
            )
            logger.info(f"[AGENT] Created conversation_id={conversation_id}")

        # Step 1: Check if skills are needed using the skill router
        logger.info(f"[AGENT] Step 1: Routing to appropriate skills")
        skill_results = []
        skills_used = []

        try:
            # Route to appropriate skills
            logger.info(f"[AGENT] Calling skill_router.route()")
            selected_skills = await self.skill_router.route(
                query=message,
                context=context or {},
            )
            logger.info(f"[AGENT] Selected skills: {selected_skills}")

            # Execute selected skills
            if selected_skills:
                logger.info(f"[AGENT] Executing {len(selected_skills)} skills")
                # Get tools dict from tool registry
                tools_dict = self.tool_registry.get_all()
                logger.info(f"[AGENT] Available tools: {list(tools_dict.keys())}")

                for skill in selected_skills:
                    # Get skill name (skill router returns skill objects)
                    skill_name = skill.name if hasattr(skill, 'name') else str(skill)
                    logger.info(f"[AGENT] -> Executing skill: {skill_name}")

                    if skill:
                        try:
                            # Check Redis cache for skill result first
                            cached_result = None
                            if self.skill_result_cache and not skill.interactive:
                                # Only cache non-interactive skills
                                cached_result = await self.skill_result_cache.get_cached_result(
                                    skill_name=skill_name,
                                    query=message,
                                    params=context,
                                    user_id=user_id,
                                )
                                if cached_result:
                                    logger.info(f"[AGENT]    ✓ Skill result retrieved from Redis cache")
                                    result = cached_result
                                    result["cached"] = True

                            # Cache miss or interactive skill - execute skill
                            if not cached_result:
                                # Track execution start time
                                start_time = datetime.utcnow()
                                logger.info(f"[AGENT]    Using utility LLM for skill execution")

                                # Prepare context with db_session for learnings (PRD-aligned)
                                skill_context = context or {}
                                skill_context["db_session"] = self.db_session
                                skill_context["user_id"] = user_id
                                skill_context["conversation_id"] = conversation_id

                                # Use execute_with_guardrails for safety
                                result = await skill.execute_with_guardrails(
                                    query=message,
                                    context=skill_context,
                                    llm=self.utility_llm,  # Use utility LLM for skill execution
                                    tools=tools_dict,
                                )

                                # Calculate latency
                                latency = (datetime.utcnow() - start_time).total_seconds()
                                result["latency"] = latency
                                result["cached"] = False
                                logger.info(f"[AGENT]    Skill '{skill_name}' completed in {latency:.2f}s")

                                # Cache the result if successful and not interactive
                                if self.skill_result_cache and not skill.interactive and result.get("success"):
                                    try:
                                        await self.skill_result_cache.cache_result(
                                            skill_name=skill_name,
                                            query=message,
                                            result=result,
                                            params=context,
                                            user_id=user_id,
                                        )
                                        logger.debug(f"[AGENT]    ✓ Skill result cached in Redis")
                                    except Exception as e:
                                        logger.warning(f"[AGENT]    Redis skill cache write failed: {e}")

                            logger.info(f"[AGENT]    Result: {result}")

                            skill_results.append({
                                "skill": skill_name,
                                "result": result,
                            })
                            if result.get("success"):
                                skills_used.append(skill_name)
                                logger.info(f"[AGENT]    ✓ Skill '{skill_name}' succeeded")

                            # Collect implicit feedback on skill execution
                            logger.info(f"[AGENT]    Collecting implicit feedback for skill '{skill_name}'")
                            await self.feedback_manager.collect_implicit_feedback(
                                skill_id=skill_name,
                                execution_result=result,
                                conversation_id=conversation_id
                            )
                        except Exception as e:
                            # Log skill execution error but continue
                            logger.error(f"[AGENT]    ✗ Skill '{skill_name}' execution error: {e}", exc_info=True)
                            skill_results.append({
                                "skill": skill_name,
                                "error": str(e),
                            })
                    else:
                        logger.warning(f"[AGENT]    Skill '{skill_name}' not found in registry")
            else:
                logger.info(f"[AGENT] No skills selected for this query")
        except Exception as e:
            # If skill routing fails, continue without skills
            logger.error(f"[AGENT] Skill routing failed: {e}", exc_info=True)

        # Step 2: Build enhanced context with skill results
        logger.info(f"[AGENT] Step 2: Building enhanced context")
        enhanced_context = context or {}
        if skill_results:
            enhanced_context["skill_results"] = skill_results
            logger.info(f"[AGENT] Added {len(skill_results)} skill results to context")

        # Step 3: Process message through conversation manager with skill results
        logger.info(f"[AGENT] Step 3: Processing message through conversation manager")
        logger.info(f"[AGENT] Calling conversation_manager.process_message()")
        response = await self.conversation_manager.process_message(
            conversation_id=conversation_id,
            user_id=user_id,
            message=message,
            parent_message_id=None,
            skill_results=skill_results if skill_results else None,
        )
        logger.info(f"[AGENT] Received response from conversation manager")
        logger.info(f"[AGENT] Response message_id: {response.get('message_id')}")
        logger.info(f"[AGENT] Response content length: {len(response.get('response', ''))}")

        # Add skills_used to response
        response["skills_used"] = skills_used
        logger.info(f"[AGENT] Skills used: {skills_used}")

        # Step 4: Selective Reflexion (LLM decides if needed)
        logger.info(f"[AGENT] Step 4: Checking if reflexion is needed")

        # Get complexity from conversation manager response
        complexity = response.get("complexity", "medium")
        logger.info(f"[AGENT]   Query complexity: {complexity}")

        if self.reflexion_system:
            try:
                # Ask LLM if reflexion would improve the response
                reflexion_decision = await self.reflexion_system.should_use_reflexion(
                    query=message,
                    initial_response=response.get("response", ""),
                    complexity=complexity,
                    skills_used=skills_used
                )

                if reflexion_decision.get("should_reflect"):
                    logger.info(f"[AGENT]   ✓ Reflexion WILL be applied")
                    logger.info(f"[AGENT]   Type: {reflexion_decision.get('reflexion_type')}")
                    logger.info(f"[AGENT]   Reasoning: {reflexion_decision.get('reasoning')}")

                    # Apply reflexion to improve response
                    improvement = await self.reflexion_system.improve_response(
                        query=message,
                        initial_response=response.get("response", ""),
                        reflexion_type=reflexion_decision.get("reflexion_type", "analytical")
                    )

                    if improvement.get("reflexion_useful"):
                        # Replace response with improved version
                        original_length = len(response.get("response", ""))
                        improved_length = len(improvement.get("improved_response", ""))

                        response["response"] = improvement["improved_response"]
                        response["reflexion_applied"] = True
                        response["reflexion_critique"] = improvement.get("critique")
                        response["reflexion_improvements"] = improvement.get("improvements_made")

                        logger.info(f"[AGENT]   ✓ Response improved via reflexion")
                        logger.info(f"[AGENT]   Original length: {original_length}, Improved length: {improved_length}")
                        logger.info(f"[AGENT]   Critique: {improvement.get('critique')}")
                    else:
                        logger.info(f"[AGENT]   ✗ Reflexion did not improve response")
                else:
                    logger.info(f"[AGENT]   ✗ Reflexion NOT needed")
                    logger.info(f"[AGENT]   Reasoning: {reflexion_decision.get('reasoning')}")
                    response["reflexion_applied"] = False

            except Exception as e:
                logger.error(f"[AGENT]   ✗ Reflexion failed: {e}", exc_info=True)
                response["reflexion_applied"] = False
        else:
            logger.warning(f"[AGENT]   Reflexion system not initialized")
            response["reflexion_applied"] = False

        # TODO: Add learning, feedback collection
        logger.info(f"[AGENT] ✓ Request processing complete")
        logger.info(f"=" * 80)

        return response

    async def stream(
        self,
        user_id: str,
        message: str,
        conversation_id: Optional[UUID] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> AsyncGenerator[str, None]:
        """
        Process user message with SMART BATCHING + TIERED STREAMING.

        Handles rapid-fire messages naturally by batching them with a debounce timer.
        Then processes with tiered streaming based on complexity.

        Example:
            User: Hiii bestiee
            User: Guess what!?
            User: im going on a date
            User: can you tell me what restaurants are good nearby!?

            [System batches messages for 1.5s, then processes together]

            AI: OMG BESTIE! A date, that's so exciting!! Let me help you find
                the perfect restaurant nearby...

        Args:
            user_id: User ID
            message: User message
            conversation_id: Optional conversation ID
            context: Optional additional context

        Yields:
            Response chunks (strings) in real-time as they're generated

        Raises:
            RuntimeError: If agent not initialized
        """
        if not self._initialized:
            raise RuntimeError("Agent not initialized. Call initialize() first.")

        # Content safety check (if enabled)
        if self.content_safety_guardrail:
            safety_context = {
                "query": message,
                "user_id": user_id,
                "conversation_id": str(conversation_id) if conversation_id else None,
            }
            passed, error_message = await self.content_safety_guardrail.check(safety_context)
            if not passed:
                logger.warning(f"[AGENT-STREAM] Content safety check failed: {error_message}")
                yield "I cannot process this request as it violates our content policy."
                return

        # Create conversation if needed
        if conversation_id is None:
            conversation_id = await self.conversation_manager.create_conversation(
                user_id=user_id, title=message[:50]
            )
            logger.info(f"[AGENT-STREAM] Created conversation_id={conversation_id}")

        # Create a queue to receive chunks from the handler
        chunk_queue = asyncio.Queue()
        enqueue_started = asyncio.Event()

        # Define handler that will be called by batcher
        async def batched_handler(user_id, message, conversation_id, context):
            """Handler called by batcher with combined message"""
            logger.info(f"[BATCHED-HANDLER] ═══════════════════════════════")
            logger.info(f"[BATCHED-HANDLER] Handler started for batched message")
            logger.info(f"[BATCHED-HANDLER] user_id={user_id}")
            logger.info(f"[BATCHED-HANDLER] conversation_id={conversation_id}")
            logger.info(f"[BATCHED-HANDLER] message length={len(message)} chars")
            logger.info(f"[BATCHED-HANDLER] message content:\n{message}")
            logger.info(f"[BATCHED-HANDLER] context={context}")
            chunk_count = 0
            try:
                async for chunk in self._stream_internal(
                    user_id, message, conversation_id, context
                ):
                    chunk_count += 1
                    await chunk_queue.put(chunk)
                logger.info(f"[BATCHED-HANDLER] ✓ Streamed {chunk_count} total chunks")
            except Exception as e:
                logger.error(f"[BATCHED-HANDLER] ✗ Exception occurred: {e}", exc_info=True)
                await chunk_queue.put(("ERROR", str(e)))
            finally:
                logger.info(f"[BATCHED-HANDLER] Sending DONE signal")
                await chunk_queue.put(("DONE", None))
                logger.info(f"[BATCHED-HANDLER] Handler complete")

        # Wrapper to signal when enqueue starts
        async def enqueue_wrapper():
            enqueue_started.set()
            await self.message_batcher.enqueue_message(
                conversation_id=conversation_id,
                user_id=user_id,
                message=message,
                context=context,
                handler=batched_handler
            )

        # Start enqueuing in background
        asyncio.create_task(enqueue_wrapper())

        # Wait for enqueue to start (ensures queue is ready)
        await enqueue_started.wait()
        logger.info(f"[AGENT-STREAM] Enqueue started, message batching in progress...")

        # Check if there's a pending batch
        batch_info = self.message_batcher.get_batch_info(conversation_id)
        if batch_info and batch_info["message_count"] > 1:
            # Multiple messages in batch, show typing indicator
            logger.info(f"[AGENT-STREAM] Batch detected: {batch_info['message_count']} messages batched together")
            logger.info(f"[AGENT-STREAM] Yielding __TYPING__ indicator to frontend")
            yield "__TYPING__"  # Special signal for frontend
        else:
            logger.info(f"[AGENT-STREAM] Single message, no batching")

        # Yield chunks as they arrive from the handler
        chunk_count = 0
        while True:
            item = await chunk_queue.get()

            if isinstance(item, tuple):
                signal, data = item
                if signal == "DONE":
                    logger.info(f"[AGENT-STREAM] ✓ DONE signal received, {chunk_count} chunks yielded")
                    break
                elif signal == "ERROR":
                    logger.error(f"[AGENT-STREAM] ✗ ERROR signal from handler: {data}")
                    raise RuntimeError(data)
            else:
                # Regular chunk
                chunk_count += 1
                yield item

        logger.info(f"[AGENT-STREAM] Stream complete")

    async def _stream_internal(
        self,
        user_id: str,
        message: str,
        conversation_id: UUID,
        context: Optional[Dict[str, Any]],
    ) -> AsyncGenerator[str, None]:
        """
        Internal streaming method that processes (possibly batched) messages.

        This is called by the message batcher after debouncing.

        Multi-message streaming approach:
        1. Plan message sequence (utility LLM decomposes intents)
        2. For each intent:
           a. Send message start signal
           b. Execute skills if needed (check cache first)
           c. Select appropriate LLM tier (alpha/beta)
           d. Stream response (direct rendering or LLM synthesis)
           e. Send message done signal
        """
        logger.info(f"[STREAM-INTERNAL] ═══════════════════════════════")
        logger.info(f"[STREAM-INTERNAL] Starting internal stream processing")
        logger.info(f"[STREAM-INTERNAL] user_id={user_id}")
        logger.info(f"[STREAM-INTERNAL] conversation_id={conversation_id}")
        logger.info(f"[STREAM-INTERNAL] message={message}")

        try:
            # Step 0: Check conversation mode (agent or skill)
            mode, active_skill = await self._check_conversation_mode(conversation_id)
            logger.info(f"[STREAM-INTERNAL] Step 0: Conversation mode check...")
            logger.info(f"[STREAM-INTERNAL]   Mode: {mode}")
            if active_skill:
                logger.info(f"[STREAM-INTERNAL]   Active skill: {active_skill}")

            # Route based on mode
            if mode == "skill":
                # Skill mode - route to active skill
                logger.info(f"[STREAM-INTERNAL] 🎯 Routing to skill mode handler")
                async for chunk in self._handle_skill_turn(
                    conversation_id, user_id, message, active_skill
                ):
                    yield chunk
                return

            # Agent mode - continue with normal flow
            logger.info(f"[STREAM-INTERNAL] Routing to agent mode handler")

            # Step 0.5: Check if any interactive skill wants to enter skill mode
            logger.info(f"[STREAM-INTERNAL] Step 0.5: Checking for skill mode entry...")
            for skill in self.skill_registry.get_all():
                if skill.interactive:
                    try:
                        should_enter = await skill.should_enter_skill_mode(
                            query=message,
                            context={"conversation_id": conversation_id, "user_id": user_id}
                        )
                        if should_enter:
                            logger.info(f"[STREAM-INTERNAL] 🎯 Skill mode triggered by '{skill.name}'!")

                            # Save user message and get assistant message ID
                            from .conversation.thread_manager import ThreadManager
                            from uuid import UUID as UUIDType
                            thread_manager = ThreadManager(self.db_session)
                            try:
                                user_id_uuid = UUIDType(user_id) if isinstance(user_id, str) else user_id
                            except (ValueError, TypeError):
                                user_id_uuid = user_id

                            user_msg_id, assistant_msg_id = await thread_manager.create_message_thread(
                                conversation_id, user_id_uuid, message
                            )
                            logger.info(f"[STREAM-INTERNAL]   ✓ User message saved: {user_msg_id}")
                            logger.info(f"[STREAM-INTERNAL]   ✓ Assistant message placeholder: {assistant_msg_id}")

                            # Enter skill mode
                            await self._enter_skill_mode(conversation_id, skill.name)
                            # Initialize session
                            session_result = await skill.initialize_session(
                                query=message,
                                context={
                                    "conversation_id": conversation_id,
                                    "user_id": user_id,
                                    "message_id": assistant_msg_id,  # For token tracking
                                    "llm_client": self.llm_router
                                }
                            )
                            # Update assistant message with skill result
                            await self._update_assistant_message_with_skill_result(
                                message_id=assistant_msg_id,
                                skill_name=skill.name,
                                content=session_result.get("response", ""),
                                state=session_result.get("state", {}),
                                turn=0,
                                render_type=session_result.get("render_type", skill.render_type),
                                data=session_result.get("data") or session_result.get("render")
                            )
                            # Yield the skill result
                            yield f"data: {json.dumps({
                                'type': 'skill_result',
                                'skill_name': skill.name,
                                'render_type': session_result.get('render_type', skill.render_type),
                                'data': session_result.get('data') or session_result.get('render', {}),
                                'message_number': 1,
                                'cached': False,
                                'timestamp': datetime.utcnow().isoformat()
                            })}\n\n"
                            yield f"data: {json.dumps({'done': True})}\n\n"
                            return
                    except Exception as e:
                        logger.error(f"[STREAM-INTERNAL] Error checking skill '{skill.name}': {e}", exc_info=True)
            logger.info(f"[STREAM-INTERNAL] No skill mode entry triggered")

            # Step 1: Plan message sequence
            logger.info(f"[STREAM-INTERNAL] Step 1: Planning message sequence...")
            intents = await self.message_planner.plan_messages(message, context)
            logger.info(f"[STREAM-INTERNAL] ✓ Planned {len(intents)} message(s)")

            # Step 2: Stream each message in sequence
            async for chunk in self._stream_multi_message(
                user_id, message, conversation_id, intents, context
            ):
                yield chunk

            logger.info(f"[STREAM-INTERNAL] ✓ Multi-message streaming complete")

        except Exception as e:
            logger.error(f"[STREAM-INTERNAL] ✗ Error in stream processing: {e}", exc_info=True)
            raise

    async def _stream_multi_message(
        self,
        user_id: str,
        query: str,
        conversation_id: UUID,
        intents: List[Any],
        context: Optional[Dict[str, Any]],
    ) -> AsyncGenerator[str, None]:
        """
        Stream multiple messages based on planned intents.

        For each intent:
        1. Signal message start
        2. Execute skills if needed (with caching)
        3. Select LLM tier
        4. Generate response (direct or synthesis)
        5. Signal message done
        """
        from .conversation.message_types import MessageStart, TextChunk, SkillResultMessage, MessageDone, ThinkingIndicator
        from .conversation.thread_manager import ThreadManager
        import json

        # ═══════════════════════════════════════════════════════════════
        # CREATE MESSAGE THREAD
        # ═══════════════════════════════════════════════════════════════
        logger.info(f"[MULTI-MESSAGE] ═══════════════════════════════")
        logger.info(f"[MULTI-MESSAGE] CREATING MESSAGE THREAD")
        logger.info(f"[MULTI-MESSAGE] ═══════════════════════════════")

        thread_manager = ThreadManager(self.db_session)
        # Convert user_id to UUID if it's a valid UUID string, otherwise use as-is
        try:
            user_id_uuid = UUID(user_id) if isinstance(user_id, str) and len(user_id) == 36 else user_id
        except ValueError:
            user_id_uuid = user_id

        user_msg_id, assistant_msg_id = await thread_manager.create_message_thread(
            conversation_id, user_id_uuid, query
        )
        logger.info(f"[MULTI-MESSAGE]   ✓ User message created: {user_msg_id}")
        logger.info(f"[MULTI-MESSAGE]   ✓ Assistant message created: {assistant_msg_id} (status='processing')")

        # Get conversation skill cache
        conversation = await self.conversation_manager.get_conversation(conversation_id)
        skill_cache = conversation.get("skill_cache", {}) if conversation else {}

        # ═══════════════════════════════════════════════════════════════
        # RETRIEVE CONVERSATION CONTEXT
        # ═══════════════════════════════════════════════════════════════
        logger.info(f"[MULTI-MESSAGE] ═══════════════════════════════")
        logger.info(f"[MULTI-MESSAGE] LOADING CONVERSATION CONTEXT")
        logger.info(f"[MULTI-MESSAGE] ═══════════════════════════════")

        # 1. Get conversation strategy and history with strategy-based filtering
        logger.info(f"[MULTI-MESSAGE] Step 1: Retrieving conversation history...")
        strategy = conversation.get("strategy", "lightweight") if conversation else "lightweight"
        logger.info(f"[MULTI-MESSAGE]   Strategy: {strategy.upper()}")

        # Get total message count first (needed for history limit calculation)
        from sqlalchemy import select, func
        from .database.models import Message as MessageModel

        message_count_result = await self.db_session.execute(
            select(func.count()).where(MessageModel.conversation_id == conversation_id)
        )
        message_count = message_count_result.scalar() or 0

        # Apply strategy-based history limit
        # - LIGHTWEIGHT: Last 5 messages only
        # - DETAILED: Last 10 messages (+ summary for older messages)
        if strategy == "lightweight":
            history_limit = 5
        elif strategy == "detailed":
            # For detailed, use 10 messages if conversation has more than 10
            # Otherwise use all available messages
            history_limit = min(10, message_count) if message_count > 10 else message_count
        else:
            history_limit = 20  # Fallback

        logger.info(f"[MULTI-MESSAGE]   History limit: {history_limit} messages (message_count={message_count})")

        conversation_history = await self.conversation_manager._get_conversation_history(
            conversation_id, limit=history_limit, exclude_message_id=str(user_msg_id)
        )
        logger.info(f"[MULTI-MESSAGE]   ✓ Retrieved {len(conversation_history)} recent messages (limit={history_limit}, excluding current)")

        # 1.5. PRD: Vector search for semantic recall (if history exists and indexer available)
        recalled_messages = []
        if len(conversation_history) >= 3 and self.message_indexer:
            logger.info(f"[MULTI-MESSAGE] Step 1.5: Searching for relevant past messages via vector embeddings...")
            recalled_messages = await self.conversation_manager._handle_message_recall(
                conversation_id=conversation_id,
                user_id=user_id,
                user_message=query,
                current_history=conversation_history
            )
            if recalled_messages:
                logger.info(f"[MULTI-MESSAGE]   ✓ Recalled {len(recalled_messages)} semantically relevant messages")
                # Prepend recalled messages to history (they provide additional context)
                conversation_history = recalled_messages + conversation_history
            else:
                logger.info(f"[MULTI-MESSAGE]   No additional messages recalled via vector search")

        # 1.6. PRD: Check if strategy should be upgraded (lightweight → detailed)
        if self.strategy_selector and strategy == "lightweight":
            # Check if upgrade is needed (every 3 messages after message 3)
            if message_count >= 3 and message_count % 3 == 0:
                logger.info(f"[MULTI-MESSAGE] Step 1.6: Checking strategy upgrade eligibility...")
                should_upgrade, upgrade_reason = await self.strategy_selector.should_upgrade_strategy(
                    current_strategy=strategy,
                    user_message=query,
                    recent_messages=conversation_history,
                    message_count=message_count
                )

                if should_upgrade:
                    logger.info(f"[MULTI-MESSAGE]   🔄 UPGRADING strategy: lightweight → detailed")
                    logger.info(f"[MULTI-MESSAGE]   Reason: {upgrade_reason}")

                    # Update conversation strategy in database
                    from sqlalchemy import update
                    from .database.models import Conversation
                    await self.db_session.execute(
                        update(Conversation)
                        .where(Conversation.id == conversation_id)
                        .values(strategy="detailed")
                    )
                    await self.db_session.commit()

                    strategy = "detailed"  # Update local variable
                    logger.info(f"[MULTI-MESSAGE]   ✓ Strategy updated to DETAILED in database")

        # 2. Analyze subject/object state
        logger.info(f"[MULTI-MESSAGE] Step 2: Analyzing subject/object state...")
        subject, current_object = await self.conversation_manager.subject_object_manager.analyze_and_update(
            conversation_id, query, {"conversation_history": conversation_history}
        )
        logger.info(f"[MULTI-MESSAGE]   ✓ Subject: {list(subject.keys()) if subject else 'None'}")
        logger.info(f"[MULTI-MESSAGE]   ✓ Object: {list(current_object.keys()) if current_object else 'None'}")

        # 3. Check cache decision
        logger.info(f"[MULTI-MESSAGE] Step 3: Checking cache eligibility...")
        subject_hash, object_hash = self.conversation_manager.subject_object_manager.compute_state_hash(
            subject, current_object
        )
        use_cache, cache_reason = await self.conversation_manager.cache_manager.should_use_cache(
            conversation_id, self.primary_llm.provider, subject_hash, object_hash
        )
        logger.info(f"[MULTI-MESSAGE]   ✓ use_cache={use_cache}, reason: {cache_reason}")

        logger.info(f"[MULTI-MESSAGE] ═══════════════════════════════")
        logger.info(f"[MULTI-MESSAGE] CONTEXT LOADED SUCCESSFULLY")
        logger.info(f"[MULTI-MESSAGE] ═══════════════════════════════")

        for msg_num, intent in enumerate(intents, 1):
            logger.info(f"[MULTI-MESSAGE] Processing message {msg_num}/{len(intents)}")
            logger.info(f"[MULTI-MESSAGE]   Intent: type={intent.type}, skills={intent.requires_skills}")

            # Signal message start
            msg_start = MessageStart(message_number=msg_num, total_messages=len(intents))
            yield f"data: {json.dumps(_message_to_frontend_dict(msg_start))}\n\n"

            # Track full response content for database saving
            full_response_content = ""

            # Track skill results for frontend re-rendering on page load
            skill_results_for_metadata = []

            # Execute skills if needed
            skill_results = []
            if intent.requires_skills and intent.wait_for_skills:
                logger.info(f"[MULTI-MESSAGE]   Executing {len(intent.requires_skills)} skills...")

                # Send thinking indicator BEFORE executing skills
                skill_names_str = ", ".join(intent.requires_skills)
                action_map = {
                    "web_search": "searching the web",
                    "calculator": "calculating",
                    "location": "finding locations",
                }
                action_text = action_map.get(intent.requires_skills[0], f"executing {intent.requires_skills[0]}")

                thinking_msg = ThinkingIndicator(
                    action=action_text,
                    message_number=msg_num
                )
                yield f"data: {json.dumps(_message_to_frontend_dict(thinking_msg))}\n\n"
                logger.info(f"[MULTI-MESSAGE]   📣 Sent thinking indicator: '{action_text}'")

                for skill_name in intent.requires_skills:
                    skill = self.skill_registry.get(skill_name)
                    if not skill:
                        logger.warning(f"[MULTI-MESSAGE]   Skill '{skill_name}' not found")
                        continue

                    # Check if this is an interactive skill that wants to enter skill mode
                    if skill.interactive:
                        skill_mode_result = await self._check_skill_mode_entry(
                            conversation_id=conversation_id,
                            query=query,
                            context={
                                "conversation_history": conversation_history,
                                "subject": subject,
                                "current_object": current_object,
                                "strategy": strategy,
                                "user_id": user_id,
                                "llm_client": self.llm_router
                            }
                        )

                        if skill_mode_result:
                            # Skill mode activated! Yield skill result and return
                            logger.info(f"[MULTI-MESSAGE]   🎯 Skill mode activated")

                            # Yield skill result message
                            skill_result_msg = SkillResultMessage(
                                render_type=skill.render_type,
                                data=skill_mode_result.get("render", {}),
                                skill_name=skill_name,
                                message_number=msg_num,
                                cached=False
                            )
                            yield f"data: {json.dumps(_message_to_frontend_dict(skill_result_msg))}\n\n"

                            # Yield done message
                            done_msg = MessageDone(message_number=msg_num)
                            yield f"data: {json.dumps(_message_to_frontend_dict(done_msg))}\n\n"

                            # Exit - skill now controls conversation
                            return

                    # Check cache first
                    cached_result = None
                    if skill.cacheable:
                        cached_result = await self.skill_cache_manager.get_cached_result(
                            skill_name=skill_name,
                            query=query,
                            skill_cache=skill_cache,
                            current_query=query
                        )

                    if cached_result:
                        logger.info(f"[MULTI-MESSAGE]   ✓ Using cached result for '{skill_name}'")
                        skill_results.append({
                            "skill": skill_name,
                            "result": cached_result,
                            "cached": True
                        })
                    else:
                        # Execute skill
                        logger.info(f"[MULTI-MESSAGE]   Executing skill '{skill_name}'...")
                        tools_dict = self.tool_registry.get_all()
                        skill_context = context or {}
                        skill_context["db_session"] = self.db_session
                        skill_context["user_id"] = user_id
                        skill_context["conversation_id"] = conversation_id

                        result = await skill.execute_with_guardrails(
                            query=query,
                            context=skill_context,
                            llm=self.utility_llm,
                            tools=tools_dict
                        )

                        skill_results.append({
                            "skill": skill_name,
                            "result": result,
                            "cached": False
                        })

                        # Cache result if skill is cacheable
                        if skill.cacheable and result.get("success"):
                            skill_cache = await self.skill_cache_manager.store_result(
                                skill_name=skill_name,
                                query=query,
                                result=result,
                                skill_cache=skill_cache,
                                ttl_minutes=skill.cache_ttl_minutes
                            )
                            # Update conversation cache
                            await self.conversation_manager.update_skill_cache(
                                conversation_id, skill_cache
                            )

                        logger.info(f"[MULTI-MESSAGE]   ✓ Skill '{skill_name}' executed")

            # Generate response based on render mode
            if skill_results:
                # Check if all skills use direct rendering (direct or skill_result modes)
                all_direct = all(
                    sr["result"].get("render_mode") in ["direct", "skill_result"]
                    for sr in skill_results
                    if sr["result"].get("success")
                )

                if all_direct:
                    # Direct rendering - send skill results to frontend
                    logger.info(f"[MULTI-MESSAGE]   Direct rendering mode")
                    for sr in skill_results:
                        if sr["result"].get("success"):
                            skill_msg = SkillResultMessage(
                                render_type=sr["result"]["render_type"],
                                data=sr["result"]["data"],
                                skill_name=sr["skill"],
                                message_number=msg_num,
                                cached=sr["cached"]
                            )
                            yield f"data: {json.dumps(_message_to_frontend_dict(skill_msg))}\n\n"

                            # Store skill result for metadata (for frontend re-rendering on reload)
                            skill_results_for_metadata.append({
                                "skill_name": sr["skill"],
                                "render_type": sr["result"]["render_type"],
                                "data": sr["result"]["data"],
                                "cached": sr["cached"]
                            })

                            # Save skill results to database for future LLM reference
                            # Format as text summary so LLM can reference it in conversation history
                            skill_name = sr["skill"]
                            skill_data = sr["result"].get("data", {})

                            if skill_name == "web_search" and "results" in skill_data:
                                # Format search results as text for conversation history
                                # CRITICAL: Include excerpts so LLM can reference actual content
                                full_response_content += f"\n[Executed web search]\n"
                                for search_group in skill_data["results"][:3]:  # All 3 search queries
                                    query = search_group.get("query", "")
                                    results = search_group.get("results", [])[:5]  # Top 5 results per query
                                    full_response_content += f"\nSearch: {query}\n"
                                    for i, res in enumerate(results, 1):
                                        title = res.get("title", "")
                                        url = res.get("url", "")
                                        excerpts = res.get("excerpts", [])

                                        full_response_content += f"{i}. {title}\n   URL: {url}\n"

                                        # Include first excerpt (truncated for context efficiency)
                                        if excerpts and len(excerpts) > 0:
                                            excerpt = excerpts[0][:500]  # First 500 chars
                                            full_response_content += f"   Excerpt: {excerpt}...\n"

                                        full_response_content += "\n"
                            elif skill_name == "calculator" and "result" in skill_data:
                                # Format calculator result
                                full_response_content += f"\n[Calculated: {skill_data['result']}]\n"
                            else:
                                # Generic format for other skills
                                full_response_content += f"\n[Skill: {skill_name} - Success]\n"
                else:
                    # LLM synthesis - generate response
                    logger.info(f"[MULTI-MESSAGE]   LLM synthesis mode")
                    llm_tier = await self.llm_tier_selector.select_tier(
                        query, intent.type, context
                    )
                    logger.info(f"[MULTI-MESSAGE]   Selected LLM tier: {llm_tier}")

                    # Get appropriate LLM
                    llm = await self._get_llm_for_tier(llm_tier)

                    # Build full prompt with PromptBuilder (includes skill results)
                    logger.info(f"[MULTI-MESSAGE] Building synthesis prompt with PromptBuilder...")
                    prompt_messages = self.conversation_manager.prompt_builder.build_prompt(
                        user_message=query,
                        subject=subject,
                        current_object=current_object,
                        conversation_history=conversation_history,
                        use_cache=use_cache,
                        skill_results=skill_results
                    )

                    # Pass prompt messages directly to LLM (preserves cache_control structure)
                    # The Anthropic client's _convert_messages() handles both dicts and LLMMessage objects
                    llm_messages = prompt_messages

                    # Stream LLM response
                    chunk_count = 0
                    async for chunk in llm.generate_stream(
                        messages=llm_messages,
                        temperature=0.7,
                        max_tokens=1000,
                        tracking_context={
                            "user_id": str(user_id_uuid),
                            "conversation_id": str(conversation_id),
                            "message_id": str(assistant_msg_id)
                        }
                    ):
                        chunk_count += 1
                        if chunk_count == 1:
                            logger.info(f"[MULTI-MESSAGE]   First chunk received: {chunk[:50]}...")
                        full_response_content += chunk
                        chunk_msg = TextChunk(content=chunk, message_number=msg_num)
                        yield f"data: {json.dumps(_message_to_frontend_dict(chunk_msg))}\n\n"

                    logger.info(f"[MULTI-MESSAGE]   Total chunks received: {chunk_count}")
                    logger.info(f"[MULTI-MESSAGE]   Full response length: {len(full_response_content)} chars")
            else:
                # No skills pre-executed
                logger.info(f"[MULTI-MESSAGE]   Direct LLM response (no skills pre-executed)")

                llm_tier = await self.llm_tier_selector.select_tier(
                    query, intent.type, context
                )
                logger.info(f"[MULTI-MESSAGE]   Selected LLM tier: {llm_tier}")

                llm = await self._get_llm_for_tier(llm_tier)

                # Check if this is a greeting before skills
                # (current message is greeting AND there's a next message with skills)
                is_greeting_before_skills = (
                    intent.type == "greeting" and
                    msg_num < len(intents) and
                    intents[msg_num].requires_skills and
                    len(intents[msg_num].requires_skills) > 0
                )

                # Build full prompt with PromptBuilder
                logger.info(f"[MULTI-MESSAGE] Building prompt with PromptBuilder...")
                logger.info(f"[MULTI-MESSAGE]   is_greeting_before_skills={is_greeting_before_skills}")
                prompt_messages = self.conversation_manager.prompt_builder.build_prompt(
                    user_message=query,
                    subject=subject,
                    current_object=current_object,
                    conversation_history=conversation_history,
                    use_cache=use_cache,
                    skill_results=None,
                    is_greeting_before_skills=is_greeting_before_skills
                )

                # Check if we should enable function calling
                # ALWAYS enable function calling as backup mechanism (let LLM decide if skills are needed)
                # Even if planner didn't detect skills, LLM might realize skills are needed from conversation context
                should_enable_function_calling = llm.supports_function_calling

                if should_enable_function_calling:
                    logger.info(f"[MULTI-MESSAGE]   ✓ LLM supports function calling - enabling tool use")

                    # Get function schemas from skill registry
                    function_schemas = self.skill_registry.get_function_schemas()
                    logger.info(f"[MULTI-MESSAGE]   Available functions: {[f['function']['name'] for f in function_schemas]}")

                    # Convert to LLMMessage format
                    # Pass prompt messages directly (preserves cache_control)
                    llm_messages = prompt_messages

                    # Log COMPLETE LLM request - NO TRUNCATION
                    logger.info(f"\n{'='*80}")
                    logger.info(f"[MULTI-MESSAGE] === FULL LLM REQUEST (WITH FUNCTION CALLING) ===")
                    logger.info(f"{'='*80}")
                    logger.info(f"Provider: {llm.__class__.__name__}")
                    logger.info(f"Temperature: 0.7, Max Tokens: 1000")
                    logger.info(f"\nTotal Messages: {len(llm_messages)}")
                    logger.info(f"\n{'-'*80}")
                    for i, msg in enumerate(llm_messages, 1):
                        role = msg.get("role") if isinstance(msg, dict) else msg.role
                        content = msg.get("content") if isinstance(msg, dict) else msg.content
                        # Handle structured content
                        if isinstance(content, list):
                            text_parts = [c.get("text", "") for c in content if c.get("type") == "text"]
                            content_str = " ".join(text_parts)
                        else:
                            content_str = str(content)
                        logger.info(f"\nMessage {i} - Role: [{role}]")
                        logger.info(f"Content Length: {len(content_str)} chars")
                        logger.info(f"FULL Content:")
                        logger.info(f"{content_str}")
                        logger.info(f"{'-'*80}")
                    logger.info(f"\nTools Available: {[f['function']['name'] for f in function_schemas]}")
                    logger.info(f"{'='*80}\n")

                    # Call LLM with tools
                    response = await llm.generate_with_tools(
                        messages=llm_messages,
                        tools=function_schemas,
                        temperature=0.7,
                        max_tokens=1000,
                        tracking_context={
                            "user_id": str(user_id_uuid),
                            "conversation_id": str(conversation_id),
                            "message_id": str(assistant_msg_id)
                        }
                    )

                    logger.info(f"[MULTI-MESSAGE]   LLM response finish_reason: {response.finish_reason}")

                    # Check if LLM wants to call tools
                    if response.tool_calls:
                        logger.info(f"[MULTI-MESSAGE]   🔧 LLM requested {len(response.tool_calls)} tool calls!")

                        # Stream any text content that came BEFORE the tool call
                        # (LLM often provides context like "Let me search for that..." before calling tools)
                        if response.content and response.content.strip():
                            logger.info(f"[MULTI-MESSAGE]   Streaming text before tool execution: {response.content[:100]}...")
                            chunk_count = 0
                            # Split into words and stream progressively for better UX
                            words = response.content.split()
                            for i, word in enumerate(words):
                                chunk = word + (" " if i < len(words) - 1 else "")
                                chunk_count += 1
                                full_response_content += chunk
                                chunk_msg = TextChunk(content=chunk, message_number=msg_num)
                                yield f"data: {json.dumps(_message_to_frontend_dict(chunk_msg))}\n\n"
                            logger.info(f"[MULTI-MESSAGE]   Streamed {chunk_count} words before tool execution")

                        # Execute each tool call
                        tool_results = []
                        for tool_call in response.tool_calls:
                            function_name = tool_call["function"]["name"]
                            function_args = tool_call["function"]["arguments"]
                            logger.info(f"[MULTI-MESSAGE]   Executing tool: {function_name}")
                            logger.info(f"[MULTI-MESSAGE]     Arguments: {function_args}")

                            # Don't send thinking indicator - LLM already explained what it's doing
                            # in the text content before the tool call

                            # Get skill and execute
                            skill = self.skill_registry.get(function_name)
                            if skill:
                                tools_dict = self.tool_registry.get_all()
                                skill_context = context or {}
                                skill_context["db_session"] = self.db_session
                                skill_context["user_id"] = user_id
                                skill_context["conversation_id"] = conversation_id

                                # Use the query from LLM's tool call arguments if provided
                                # Otherwise fall back to original user query
                                tool_query = function_args.get("query", query) if isinstance(function_args, dict) else query
                                logger.info(f"[MULTI-MESSAGE]     Using query: {tool_query}")

                                result = await skill.execute_with_guardrails(
                                    query=tool_query,
                                    context=skill_context,
                                    llm=self.utility_llm,
                                    tools=tools_dict
                                )

                                tool_results.append({
                                    "skill": function_name,
                                    "result": result,
                                    "cached": False
                                })
                                logger.info(f"[MULTI-MESSAGE]   ✓ Tool '{function_name}' executed successfully")
                            else:
                                logger.warning(f"[MULTI-MESSAGE]   ✗ Skill '{function_name}' not found in registry")

                        # Check if skills support direct rendering (direct or skill_result modes)
                        # Same logic as when skills are pre-executed by planner
                        all_direct_render = all(
                            result.get("result", {}).get("render_mode") in ["direct", "skill_result"]
                            for result in tool_results
                            if result.get("result", {}).get("success")
                        )

                        if all_direct_render and tool_results:
                            # Direct render mode - stream skill results directly to frontend
                            logger.info(f"[MULTI-MESSAGE]   ✓ Skills use direct rendering - streaming results without LLM synthesis")

                            for result in tool_results:
                                skill_output = result.get("result", {})

                                if skill_output.get("success"):
                                    # Stream as SkillResultMessage (same format as pre-executed skills)
                                    from skillgraph.conversation.message_types import SkillResultMessage
                                    skill_msg = SkillResultMessage(
                                        render_type=skill_output.get("render_type", "text"),
                                        data=skill_output.get("data", {}),
                                        skill_name=result.get("skill", "unknown"),
                                        message_number=msg_num,
                                        cached=result.get("cached", False)
                                    )
                                    yield f"data: {json.dumps(_message_to_frontend_dict(skill_msg))}\n\n"

                                    # Save skill results to database for future LLM reference
                                    # Format as text summary so LLM can reference it in conversation history
                                    skill_name = result.get("skill", "unknown")
                                    skill_data = skill_output.get("data", {})

                                    if skill_name == "web_search" and "results" in skill_data:
                                        # Format search results as text for conversation history
                                        full_response_content += f"\n[Executed web search]\n"
                                        for search_group in skill_data["results"][:2]:  # First 2 search queries
                                            query = search_group.get("query", "")
                                            results = search_group.get("results", [])[:3]  # Top 3 results per query
                                            full_response_content += f"\nSearch: {query}\n"
                                            for i, res in enumerate(results, 1):
                                                title = res.get("title", "")
                                                url = res.get("url", "")
                                                full_response_content += f"{i}. {title}\n   {url}\n"
                                    elif skill_name == "calculator" and "result" in skill_data:
                                        # Format calculator result
                                        full_response_content += f"\n[Calculated: {skill_data['result']}]\n"
                                    else:
                                        # Generic format for other skills
                                        full_response_content += f"\n[Skill: {skill_name} - Success]\n"

                            logger.info(f"[MULTI-MESSAGE]   ✓ Direct skill results streamed")
                        else:
                            # LLM synthesis mode - let LLM format the results
                            logger.info(f"[MULTI-MESSAGE]   Synthesizing response with tool results...")
                            prompt_messages_with_tools = self.conversation_manager.prompt_builder.build_prompt(
                                user_message=query,
                                subject=subject,
                                current_object=current_object,
                                conversation_history=conversation_history,
                                use_cache=False,  # Don't cache when tools were called
                                skill_results=tool_results
                            )

                            # Convert and stream
                            llm_messages_synth = []
                            # Pass prompt messages directly (preserves cache_control)
                            llm_messages_synth = prompt_messages_with_tools

                            logger.info(f"[MULTI-MESSAGE]   Streaming synthesis response...")
                            chunk_count = 0
                            async for chunk in llm.generate_stream(
                                messages=llm_messages_synth,
                                temperature=0.7,
                                max_tokens=1000,
                                tracking_context={
                                    "user_id": str(user_id_uuid),
                                    "conversation_id": str(conversation_id),
                                    "message_id": str(assistant_msg_id)
                                }
                            ):
                                chunk_count += 1
                                if chunk_count == 1:
                                    logger.info(f"[MULTI-MESSAGE]   First chunk: {chunk[:50]}...")
                                full_response_content += chunk
                                chunk_msg = TextChunk(content=chunk, message_number=msg_num)
                                yield f"data: {json.dumps(_message_to_frontend_dict(chunk_msg))}\n\n"

                            logger.info(f"[MULTI-MESSAGE]   Total chunks: {chunk_count}")
                    else:
                        # No tool calls - need to re-stream the response properly
                        logger.info(f"[MULTI-MESSAGE]   No tool calls - re-streaming response with generate_stream()")

                        # Re-generate with streaming (generate_with_tools was non-streaming)
                        chunk_count = 0
                        async for chunk in llm.generate_stream(
                            messages=llm_messages,
                            temperature=0.7,
                            max_tokens=1000,
                            tracking_context={
                                "user_id": str(user_id_uuid),
                                "conversation_id": str(conversation_id),
                                "message_id": str(assistant_msg_id)
                            }
                        ):
                            chunk_count += 1
                            if chunk_count == 1:
                                logger.info(f"[MULTI-MESSAGE]   First chunk received: {chunk[:50]}...")
                            full_response_content += chunk
                            chunk_msg = TextChunk(content=chunk, message_number=msg_num)
                            yield f"data: {json.dumps(_message_to_frontend_dict(chunk_msg))}\n\n"

                        logger.info(f"[MULTI-MESSAGE]   Total chunks streamed: {chunk_count}")

                else:
                    # LLM doesn't support function calling - fall back to regular streaming
                    logger.info(f"[MULTI-MESSAGE]   ✗ LLM doesn't support function calling - using regular streaming")
                    prompt_messages = self.conversation_manager.prompt_builder.build_prompt(
                        user_message=query,
                        subject=subject,
                        current_object=current_object,
                        conversation_history=conversation_history,
                        use_cache=use_cache,
                        skill_results=None,
                        is_greeting_before_skills=is_greeting_before_skills
                    )

                    # Pass prompt messages directly (preserves cache_control structure)
                    llm_messages = prompt_messages

                    # Log COMPLETE LLM request - NO TRUNCATION
                    logger.info(f"\n{'='*80}")
                    logger.info(f"[MULTI-MESSAGE] === FULL LLM REQUEST (NO FUNCTION CALLING) ===")
                    logger.info(f"{'='*80}")
                    logger.info(f"Provider: {llm.__class__.__name__}")
                    logger.info(f"Temperature: 0.7, Max Tokens: 1000")
                    logger.info(f"\nTotal Messages: {len(llm_messages)}")
                    logger.info(f"\n{'-'*80}")
                    for i, msg in enumerate(llm_messages, 1):
                        role = msg.get("role") if isinstance(msg, dict) else msg.role
                        content = msg.get("content") if isinstance(msg, dict) else msg.content
                        # Handle structured content
                        if isinstance(content, list):
                            text_parts = [c.get("text", "") for c in content if c.get("type") == "text"]
                            content_str = " ".join(text_parts)
                        else:
                            content_str = str(content)
                        logger.info(f"\nMessage {i} - Role: [{role}]")
                        logger.info(f"Content Length: {len(content_str)} chars")
                        logger.info(f"FULL Content:")
                        logger.info(f"{content_str}")
                        logger.info(f"{'-'*80}")
                    logger.info(f"{'='*80}\n")

                    # Stream LLM response
                    chunk_count = 0
                    async for chunk in llm.generate_stream(
                        messages=llm_messages,
                        temperature=0.7,
                        max_tokens=1000,
                        tracking_context={
                            "user_id": str(user_id_uuid),
                            "conversation_id": str(conversation_id),
                            "message_id": str(assistant_msg_id)
                        }
                    ):
                        chunk_count += 1
                        if chunk_count == 1:
                            logger.info(f"[MULTI-MESSAGE]   First chunk received: {chunk[:50]}...")
                        full_response_content += chunk
                        chunk_msg = TextChunk(content=chunk, message_number=msg_num)
                        yield f"data: {json.dumps(_message_to_frontend_dict(chunk_msg))}\n\n"

                    logger.info(f"[MULTI-MESSAGE]   Total chunks received: {chunk_count}")
                    logger.info(f"[MULTI-MESSAGE]   Full response length: {len(full_response_content)} chars")

            # Signal message done
            msg_done = MessageDone(message_number=msg_num)
            yield f"data: {json.dumps(_message_to_frontend_dict(msg_done))}\n\n"

            logger.info(f"[MULTI-MESSAGE] ✓ Message {msg_num} complete")

        # ═══════════════════════════════════════════════════════════════
        # UPDATE ASSISTANT MESSAGE IN DATABASE
        # ═══════════════════════════════════════════════════════════════
        logger.info(f"[MULTI-MESSAGE] ═══════════════════════════════")
        logger.info(f"[MULTI-MESSAGE] SAVING TO DATABASE")
        logger.info(f"[MULTI-MESSAGE] ═══════════════════════════════")

        # Combine all message responses into one (for database storage)
        if full_response_content:
            # LLM generated a response
            combined_response = full_response_content
        elif skill_results:
            # Direct skill rendering - store the actual skill results JSON
            # This allows future prompts to reference the data
            skill_data_for_storage = []
            for sr in skill_results:
                if sr["result"].get("success"):
                    skill_data_for_storage.append({
                        "skill": sr["skill"],
                        "data": sr["result"]["data"],
                        "cached": sr.get("cached", False)
                    })
            combined_response = f"**Skill Results:**\n```json\n{json.dumps(skill_data_for_storage, indent=2)}\n```"
        else:
            combined_response = "[No response generated]"

        logger.info(f"[MULTI-MESSAGE] Updating assistant message {assistant_msg_id}...")
        logger.info(f"[MULTI-MESSAGE]   Content length: {len(combined_response)} chars")
        logger.info(f"[MULTI-MESSAGE]   Status: completed")

        # Prepare extra_metadata with skill results for frontend re-rendering
        extra_metadata = {}
        if skill_results_for_metadata:
            extra_metadata["skill_results"] = skill_results_for_metadata
            logger.info(f"[MULTI-MESSAGE]   Storing {len(skill_results_for_metadata)} skill result(s) in metadata")

        await thread_manager.update_assistant_message(
            assistant_msg_id,
            combined_response,
            status="completed",
            subject_snapshot=subject,
            object_snapshot=current_object,
            extra_metadata=extra_metadata if extra_metadata else None
        )

        logger.info(f"[MULTI-MESSAGE]   ✓ Assistant message saved to database with status='completed'")

        # ═══════════════════════════════════════════════════════════════
        # UPDATE CACHE STATE FOR NEXT MESSAGE
        # ═══════════════════════════════════════════════════════════════
        logger.info(f"[MULTI-MESSAGE] Updating cache state...")
        await self.conversation_manager.cache_manager.update_cache_state(
            conversation_id,
            self.primary_llm.provider,
            subject_hash,
            object_hash
        )
        logger.info(f"[MULTI-MESSAGE]   ✓ Cache state updated (provider={self.primary_llm.provider})")

        # ═══════════════════════════════════════════════════════════════
        # INDEX MESSAGES FOR VECTOR SEARCH / SEMANTIC RECALL
        # ═══════════════════════════════════════════════════════════════
        logger.info(f"[MULTI-MESSAGE] Indexing messages for vector search...")
        await self.conversation_manager._index_current_messages(
            conversation_id=conversation_id,
            user_id=user_id,
            user_msg_id=user_msg_id,
            assistant_msg_id=assistant_msg_id,
            user_message=query,
            assistant_response=combined_response
        )

        logger.info(f"[MULTI-MESSAGE] ═══════════════════════════════")
        logger.info(f"[MULTI-MESSAGE] ALL MESSAGES COMPLETE")
        logger.info(f"[MULTI-MESSAGE] ═══════════════════════════════")

    async def _get_llm_for_tier(self, tier: str) -> BaseLLM:
        """Get LLM instance for specified tier."""
        if tier == "alpha":
            llm = LLMFactory(self.config, db_session=self.db_session).create_llm("alpha")
            logger.info(f"[LLM_FACTORY] Created ALPHA tier LLM: {llm.__class__.__name__}")
            logger.info(f"[LLM_FACTORY]   Provider: {llm.provider if hasattr(llm, 'provider') else 'unknown'}")
            logger.info(f"[LLM_FACTORY]   Model: {llm.model if hasattr(llm, 'model') else 'unknown'}")
            return llm
        else:  # beta
            llm = LLMFactory(self.config, db_session=self.db_session).create_llm("beta")
            logger.info(f"[LLM_FACTORY] Created BETA tier LLM: {llm.__class__.__name__}")
            logger.info(f"[LLM_FACTORY]   Provider: {llm.provider if hasattr(llm, 'provider') else 'unknown'}")
            logger.info(f"[LLM_FACTORY]   Model: {llm.model if hasattr(llm, 'model') else 'unknown'}")
            return llm

    def _build_synthesis_prompt(self, query: str, skill_results: List[Dict]) -> str:
        """Build prompt for LLM to synthesize skill results."""
        prompt_parts = [f"User query: {query}\n\n"]
        prompt_parts.append("Skill execution results:\n")

        for sr in skill_results:
            skill_name = sr["skill"]
            result = sr["result"]
            if result.get("success"):
                prompt_parts.append(f"\n**{skill_name}**:")
                prompt_parts.append(f"{result.get('result', '')}\n")

        prompt_parts.append("\nBased on the skill results above, provide a helpful response to the user's query.")

        return "".join(prompt_parts)

    async def _stream_simple(
        self,
        user_id: str,
        message: str,
        conversation_id: UUID,
        context: Optional[Dict[str, Any]],
    ) -> AsyncGenerator[str, None]:
        """
        Tier 1: SIMPLE queries - Pure speed, minimal context.

        Flow:
        1. Create message thread
        2. Build minimal prompt (no Subject-Object, no history, no caching)
        3. Route to utility LLM (cheapest, fastest)
        4. Stream response
        5. Update message thread

        Target latency: <0.5s
        """
        logger.info(f"[TIER-1-SIMPLE] ═══════════════════════════════")
        logger.info(f"[TIER-1-SIMPLE] Starting TIER 1 processing (Pure Speed)")

        full_response = ""

        try:
            # Step 1: Create message thread
            logger.info(f"[TIER-1-SIMPLE] Step 1: Creating message thread...")
            from .conversation.thread_manager import ThreadManager
            thread_manager = ThreadManager(self.db_session)
            user_msg_id, assistant_msg_id = await thread_manager.create_message_thread(
                conversation_id, user_id, message
            )
            logger.info(f"[TIER-1-SIMPLE] ✓ Message thread created (user_msg={user_msg_id}, assistant_msg={assistant_msg_id})")

            # Step 1.5: PRD - Strategy selection (first 2 messages only)
            logger.info(f"[TIER-1-SIMPLE] Step 1.5: Strategy selection (PRD)...")
            from sqlalchemy import select, func
            from .database.models import Message as MessageModel
            message_count_result = await self.db_session.execute(
                select(func.count()).where(MessageModel.conversation_id == conversation_id)
            )
            message_count = message_count_result.scalar() or 0
            if message_count <= 2 and self.strategy_selector:
                strategy = await self.conversation_manager._handle_strategy_selection(
                    conversation_id, message, message_count
                )
                logger.info(f"[TIER-1-SIMPLE]   ✓ Strategy selected: {strategy}")

            # Step 2: Build minimal prompt (no context)
            logger.info(f"[TIER-1-SIMPLE] Step 2: Building minimal prompt (no Subject-Object, no history, no cache)...")
            messages = self.conversation_manager.prompt_builder.build_prompt(
                user_message=message,
                subject={},
                current_object={},
                conversation_history=[],
                use_cache=False,
                skill_results=[],
            )
            logger.info(f"[TIER-1-SIMPLE] ✓ Prompt built with {len(messages)} messages")
            logger.info(f"[TIER-1-SIMPLE] PROMPT DETAILS:")
            for i, msg in enumerate(messages):
                content_str = str(msg['content'])
                logger.info(f"[TIER-1-SIMPLE]   Message {i+1}: role={msg['role']}, content_length={len(content_str)} chars")
                logger.info(f"[TIER-1-SIMPLE]   Full Content:\n{content_str}")

            # Step 3: Route to utility LLM (fast & cheap)
            logger.info(f"[TIER-1-SIMPLE] Step 3: Routing to LLM...")
            selected_llm = self.llm_router.route(complexity="simple")
            logger.info(f"[TIER-1-SIMPLE] ✓ Selected LLM: {selected_llm.model}")
            logger.info(f"[TIER-1-SIMPLE]   Provider: {selected_llm.provider}")
            logger.info(f"[TIER-1-SIMPLE]   Temperature: 0.7")
            logger.info(f"[TIER-1-SIMPLE]   Max tokens: 2048")

            # Step 4: Stream response
            logger.info(f"[TIER-1-SIMPLE] Step 4: Streaming response from LLM...")
            chunk_count = 0
            async for chunk in selected_llm.generate_stream(
                messages=messages,
                temperature=0.7,
                max_tokens=2048,
                tracking_context={
                    "user_id": str(user_id),
                    "conversation_id": str(conversation_id),
                    "message_id": str(assistant_msg_id)
                }
            ):
                chunk_count += 1
                full_response += chunk
                yield chunk
            logger.info(f"[TIER-1-SIMPLE] ✓ Streaming complete ({chunk_count} chunks, {len(full_response)} chars total)")

            # Step 5: Update assistant message
            logger.info(f"[TIER-1-SIMPLE] Step 5: Updating assistant message in database...")
            logger.info(f"[TIER-1-SIMPLE] Full response:\n{full_response}")
            await thread_manager.update_assistant_message(
                assistant_msg_id, full_response, "completed"
            )
            logger.info(f"[TIER-1-SIMPLE] ✓ Assistant message updated")

            # Index messages for recall
            await self._index_messages(conversation_id, user_id, message, full_response)

            logger.info(f"[TIER-1-SIMPLE] ✓ TIER 1 Complete")

        except Exception as e:
            logger.error(f"[TIER-1-SIMPLE] ✗ Error in TIER 1: {e}", exc_info=True)
            raise

    async def _stream_medium(
        self,
        user_id: str,
        message: str,
        conversation_id: UUID,
        context: Optional[Dict[str, Any]],
    ) -> AsyncGenerator[str, None]:
        """
        Tier 2: MEDIUM queries - Full context, background reflexion.

        Flow:
        1. Create message thread
        2. Analyze Subject-Object (sync, ~200ms)
        3. Get conversation history
        4. Check cache state
        5. Build full prompt with cache_control
        6. Route to appropriate LLM
        7. Stream response
        8. Update message thread
        9. Background reflexion (async, non-blocking)

        Target latency: <1.5s
        """
        logger.info(f"[STREAM-MEDIUM] Starting Tier 2 stream")

        full_response = ""

        try:
            # Step 1: Create message thread
            from .conversation.thread_manager import ThreadManager
            thread_manager = ThreadManager(self.db_session)
            user_msg_id, assistant_msg_id = await thread_manager.create_message_thread(
                conversation_id, user_id, message
            )

            # Step 1.5: PRD - Strategy selection (first 2 messages only)
            logger.info(f"[STREAM-MEDIUM] Step 1.5: Strategy selection (PRD)...")
            from sqlalchemy import select, func
            from .database.models import Message as MessageModel, Conversation
            message_count_result = await self.db_session.execute(
                select(func.count()).where(MessageModel.conversation_id == conversation_id)
            )
            message_count = message_count_result.scalar() or 0
            strategy = None
            if message_count <= 2 and self.strategy_selector:
                strategy = await self.conversation_manager._handle_strategy_selection(
                    conversation_id, message, message_count
                )
                logger.info(f"[STREAM-MEDIUM]   ✓ Strategy selected: {strategy}")
            else:
                # Get existing strategy
                conv_result = await self.db_session.execute(
                    select(Conversation.strategy).where(Conversation.id == conversation_id)
                )
                strategy = conv_result.scalar() or "lightweight"
                logger.info(f"[STREAM-MEDIUM]   Current strategy: {strategy}")

            # Step 2: Subject-Object analysis (KEEP - "heart of conversation")
            logger.info(f"[STREAM-MEDIUM] Analyzing Subject-Object")
            subject, current_object = await self.conversation_manager.subject_object_manager.analyze_and_update(
                conversation_id, message, context or {}
            )

            # Update snapshots
            await thread_manager.update_message_snapshots(user_msg_id, subject, current_object)
            await thread_manager.update_message_snapshots(assistant_msg_id, subject, current_object)

            # Step 2.5: Execute skills (if needed) - 3-tier hybrid routing
            logger.info(f"[STREAM-MEDIUM] Step 2.5: Routing to skills (3-tier hybrid)...")
            skill_results = []
            skills_used = []
            selected_skills = await self.skill_router.route(
                query=message, context=context or {}
            )

            if selected_skills:
                logger.info(f"[STREAM-MEDIUM]   ✓ Skills selected: {[s.name for s in (selected_skills if isinstance(selected_skills, list) else [selected_skills])]}")
                tools_dict = self.tool_registry.get_all()
                skills_to_execute = selected_skills if isinstance(selected_skills, list) else [selected_skills]

                for skill in skills_to_execute:
                    skill_name = skill.name if hasattr(skill, 'name') else str(skill)
                    if skill:
                        try:
                            # Prepare context with db_session for learnings (PRD-aligned)
                            skill_context = context or {}
                            skill_context["db_session"] = self.db_session
                            skill_context["user_id"] = user_id
                            skill_context["conversation_id"] = conversation_id

                            logger.info(f"[STREAM-MEDIUM]   Executing skill: {skill_name}")
                            result = await skill.execute_with_guardrails(
                                query=message, context=skill_context,
                                llm=self.utility_llm, tools=tools_dict
                            )
                            skill_results.append({"skill": skill_name, "result": result})
                            if result.get("success"):
                                skills_used.append(skill_name)
                                logger.info(f"[STREAM-MEDIUM]   ✓ Skill '{skill_name}' succeeded")
                        except Exception as e:
                            logger.error(f"[STREAM-MEDIUM]   ✗ Skill '{skill_name}' error: {e}")
            else:
                logger.info(f"[STREAM-MEDIUM]   No skills needed for this query")

            logger.info(f"[STREAM-MEDIUM] Executed {len(skills_used)} skills")

            # Step 3: PRD - Summarization check (every 10 messages for detailed conversations)
            logger.info(f"[STREAM-MEDIUM] Step 3: Check summarization (PRD)...")
            summary = await self.conversation_manager._handle_summarization(conversation_id, message_count, strategy)

            # Step 4: Get conversation history
            logger.info(f"[STREAM-MEDIUM] Step 4: Getting conversation history")
            conversation_history = await self.conversation_manager._get_conversation_history(
                conversation_id, limit=20, exclude_message_id=user_msg_id
            )

            # Step 5: PRD - Message recall (auto-detect out-of-context queries)
            logger.info(f"[STREAM-MEDIUM] Step 5: Message recall (PRD)...")
            recalled_messages = await self.conversation_manager._handle_message_recall(
                conversation_id, user_id, message, conversation_history
            )
            if recalled_messages:
                logger.info(f"[STREAM-MEDIUM]   ✓ Adding {len(recalled_messages)} recalled messages to context")
                conversation_history = recalled_messages + conversation_history

            # Step 4: Check cache
            subject_hash, object_hash = self.conversation_manager.subject_object_manager.compute_state_hash(
                subject, current_object
            )
            use_cache, cache_reason = await self.conversation_manager.cache_manager.should_use_cache(
                conversation_id, self.primary_llm.provider, subject_hash, object_hash
            )
            logger.info(f"[STREAM-MEDIUM] Cache: {use_cache}, reason: {cache_reason}")

            # Step 5: Build full prompt with cache_control and skill results
            messages = self.conversation_manager.prompt_builder.build_prompt(
                user_message=message,
                subject=subject,
                current_object=current_object,
                conversation_history=conversation_history,
                use_cache=use_cache,
                skill_results=skill_results,  # Include skill results in prompt
            )

            # Step 6: Route to appropriate LLM
            selected_llm = self.llm_router.route(complexity="medium")
            logger.info(f"[STREAM-MEDIUM] LLM: {selected_llm.model}")

            # Step 7: Stream response
            logger.info(f"[STREAM-MEDIUM] Streaming from LLM")
            async for chunk in selected_llm.generate_stream(
                messages=messages,
                temperature=0.7,
                max_tokens=4096,
                tracking_context={
                    "user_id": str(user_id),
                    "conversation_id": str(conversation_id),
                    "message_id": str(assistant_msg_id)
                }
            ):
                full_response += chunk
                yield chunk

            # Step 8: Update assistant message
            logger.info(f"[STREAM-MEDIUM] Updating message ({len(full_response)} chars)")
            await thread_manager.update_assistant_message(
                assistant_msg_id, full_response, "completed", subject, current_object
            )

            # Update cache & timestamp
            await self.conversation_manager.cache_manager.update_cache_state(
                conversation_id, self.primary_llm.provider, subject_hash, object_hash
            )
            await self.conversation_manager._update_conversation_timestamp(conversation_id)

            # Step 9: Index messages for recall
            await self._index_messages(conversation_id, user_id, message, full_response)

            # Step 10: Background reflexion (non-blocking)
            logger.info(f"[STREAM-MEDIUM] Triggering background reflexion")
            # Fire-and-forget reflexion analysis
            import asyncio
            asyncio.create_task(
                self._background_reflexion_analysis(
                    conversation_id, message, full_response, "medium", []
                )
            )

            logger.info(f"[STREAM-MEDIUM] ✓ Complete")

        except Exception as e:
            logger.error(f"[STREAM-MEDIUM] ✗ Error: {e}", exc_info=True)
            raise

    async def _stream_complex(
        self,
        user_id: str,
        message: str,
        conversation_id: UUID,
        context: Optional[Dict[str, Any]],
    ) -> AsyncGenerator[str, None]:
        """
        Tier 3: COMPLEX queries - Skills + pre-reflexion quality check.

        Flow:
        1. Create message thread
        2. Analyze Subject-Object
        3. Execute skills
        4. Get conversation history
        5. Check cache state
        6. Build full prompt with skills
        7. Route to best LLM (alpha)
        8. Generate initial response
        9. Pre-reflexion quality check
        10. Stream response (original or improved)
        11. Update message thread

        Target latency: 2-5s (quality > speed)
        """
        logger.info(f"[STREAM-COMPLEX] Starting Tier 3 stream")

        full_response = ""
        skills_used = []

        try:
            # Step 1: Create message thread
            from .conversation.thread_manager import ThreadManager
            thread_manager = ThreadManager(self.db_session)
            user_msg_id, assistant_msg_id = await thread_manager.create_message_thread(
                conversation_id, user_id, message
            )

            # Step 1.5: PRD - Strategy selection (first 2 messages only)
            logger.info(f"[STREAM-COMPLEX] Step 1.5: Strategy selection (PRD)...")
            from sqlalchemy import select, func
            from .database.models import Message as MessageModel, Conversation
            message_count_result = await self.db_session.execute(
                select(func.count()).where(MessageModel.conversation_id == conversation_id)
            )
            message_count = message_count_result.scalar() or 0
            strategy = None
            if message_count <= 2 and self.strategy_selector:
                strategy = await self.conversation_manager._handle_strategy_selection(
                    conversation_id, message, message_count
                )
                logger.info(f"[STREAM-COMPLEX]   ✓ Strategy selected: {strategy}")
            else:
                # Get existing strategy
                conv_result = await self.db_session.execute(
                    select(Conversation.strategy).where(Conversation.id == conversation_id)
                )
                strategy = conv_result.scalar() or "lightweight"
                logger.info(f"[STREAM-COMPLEX]   Current strategy: {strategy}")

            # Step 2: PRD - Summarization check (every 10 messages for detailed conversations)
            logger.info(f"[STREAM-COMPLEX] Step 2: Check summarization (PRD)...")
            summary = await self.conversation_manager._handle_summarization(conversation_id, message_count, strategy)

            # Step 3: Subject-Object analysis
            logger.info(f"[STREAM-COMPLEX] Step 3: Analyzing Subject-Object")
            subject, current_object = await self.conversation_manager.subject_object_manager.analyze_and_update(
                conversation_id, message, context or {}
            )

            await thread_manager.update_message_snapshots(user_msg_id, subject, current_object)
            await thread_manager.update_message_snapshots(assistant_msg_id, subject, current_object)

            # Step 4: Execute skills (with learnings loaded via execute_with_guardrails)
            logger.info(f"[STREAM-COMPLEX] Executing skills")
            skill_results = []
            selected_skills = await self.skill_router.route(
                query=message, context=context or {}
            )

            if selected_skills:
                tools_dict = self.tool_registry.get_all()
                for skill in selected_skills:
                    skill_name = skill.name if hasattr(skill, 'name') else str(skill)
                    if skill:
                        try:
                            # Prepare context with db_session for learnings (PRD-aligned)
                            skill_context = context or {}
                            skill_context["db_session"] = self.db_session
                            skill_context["user_id"] = user_id
                            skill_context["conversation_id"] = conversation_id

                            result = await skill.execute_with_guardrails(
                                query=message, context=skill_context,
                                llm=self.utility_llm, tools=tools_dict
                            )
                            skill_results.append({"skill": skill_name, "result": result})
                            if result.get("success"):
                                skills_used.append(skill_name)
                        except Exception as e:
                            logger.error(f"[STREAM-COMPLEX] Skill error: {e}")

            logger.info(f"[STREAM-COMPLEX] Executed {len(skills_used)} skills")

            # Step 5: Get conversation history
            logger.info(f"[STREAM-COMPLEX] Step 5: Getting conversation history")
            conversation_history = await self.conversation_manager._get_conversation_history(
                conversation_id, limit=20, exclude_message_id=user_msg_id
            )

            # Step 6: PRD - Message recall (auto-detect out-of-context queries)
            logger.info(f"[STREAM-COMPLEX] Step 6: Message recall (PRD)...")
            recalled_messages = await self.conversation_manager._handle_message_recall(
                conversation_id, user_id, message, conversation_history
            )
            if recalled_messages:
                logger.info(f"[STREAM-COMPLEX]   ✓ Adding {len(recalled_messages)} recalled messages to context")
                conversation_history = recalled_messages + conversation_history

            # Step 7: Check cache
            subject_hash, object_hash = self.conversation_manager.subject_object_manager.compute_state_hash(
                subject, current_object
            )
            use_cache, cache_reason = await self.conversation_manager.cache_manager.should_use_cache(
                conversation_id, self.primary_llm.provider, subject_hash, object_hash
            )

            # Step 6: Build full prompt with skills
            messages = self.conversation_manager.prompt_builder.build_prompt(
                user_message=message,
                subject=subject,
                current_object=current_object,
                conversation_history=conversation_history,
                use_cache=use_cache,
                skill_results=skill_results,
            )

            # Step 7: Route to best LLM (alpha for complex)
            selected_llm = self.llm_router.route(complexity="complex")
            logger.info(f"[STREAM-COMPLEX] LLM: {selected_llm.model}")

            # Step 8: Generate initial response (non-streaming for quality check)
            logger.info(f"[STREAM-COMPLEX] Generating initial response")
            initial_response = await selected_llm.generate(
                messages=messages, temperature=0.7, max_tokens=4096
            )
            initial_content = initial_response.content

            # Step 9: Pre-reflexion quality check
            logger.info(f"[STREAM-COMPLEX] Pre-reflexion quality check")
            reflexion_decision = await self.reflexion_system.should_use_reflexion(
                query=message,
                initial_response=initial_content,
                complexity="complex",
                skills_used=skills_used
            )

            if reflexion_decision.get("should_reflect"):
                logger.info(f"[STREAM-COMPLEX] Applying reflexion (reason: {reflexion_decision.get('reasoning')})")
                improved_response = await self.reflexion_system.reflect(
                    query=message,
                    initial_response=initial_content,
                    context={"subject": subject, "object": current_object},
                    max_attempts=2
                )
                if improved_response.get("improved_response"):
                    final_content = improved_response["improved_response"]
                    logger.info(f"[STREAM-COMPLEX] Using improved response")
                else:
                    final_content = initial_content
                    logger.info(f"[STREAM-COMPLEX] Using original response")
            else:
                final_content = initial_content
                logger.info(f"[STREAM-COMPLEX] Skipping reflexion (reason: {reflexion_decision.get('reasoning')})")

            # Step 10: Stream response (chunk pre-generated response)
            logger.info(f"[STREAM-COMPLEX] Streaming response ({len(final_content)} chars)")
            for i in range(0, len(final_content), 50):
                chunk = final_content[i:i+50]
                yield chunk
                full_response += chunk

            # Step 11: Update assistant message
            await thread_manager.update_assistant_message(
                assistant_msg_id, full_response, "completed", subject, current_object
            )

            # Update cache & timestamp
            await self.conversation_manager.cache_manager.update_cache_state(
                conversation_id, self.primary_llm.provider, subject_hash, object_hash
            )
            await self.conversation_manager._update_conversation_timestamp(conversation_id)

            # Step 12: Index messages for recall
            await self._index_messages(conversation_id, user_id, message, full_response)

            logger.info(f"[STREAM-COMPLEX] ✓ Complete")

        except Exception as e:
            logger.error(f"[STREAM-COMPLEX] ✗ Error: {e}", exc_info=True)
            raise

    async def _background_reflexion_analysis(
        self,
        conversation_id: UUID,
        query: str,
        response: str,
        complexity: str,
        skills_used: list
    ) -> None:
        """
        Background reflexion analysis for learning (non-blocking).

        This runs after streaming completes and doesn't block the user.
        Stores insights for future improvement.
        """
        try:
            logger.info(f"[BACKGROUND-REFLEXION] Starting analysis for conversation {conversation_id}")

            # Check if reflexion is needed
            decision = await self.reflexion_system.should_use_reflexion(
                query=query,
                initial_response=response,
                complexity=complexity,
                skills_used=skills_used
            )

            if decision.get("should_reflect"):
                logger.info(f"[BACKGROUND-REFLEXION] Running reflexion analysis")
                # Analyze response for learning
                # This could store insights in database for future reference
                # For now, just log the analysis
                logger.info(f"[BACKGROUND-REFLEXION] Analysis complete (reason: {decision.get('reasoning')})")
            else:
                logger.info(f"[BACKGROUND-REFLEXION] Skipping analysis (reason: {decision.get('reasoning')})")

        except Exception as e:
            logger.error(f"[BACKGROUND-REFLEXION] Error: {e}", exc_info=True)
            # Don't raise - this is fire-and-forget

    async def classify_complexity(self, message: str) -> str:
        """
        Classify query complexity for LLM routing.

        Complexity Levels:
        - simple: Factual queries, greetings, simple calculations
        - moderate: Analysis, comparisons, multi-step reasoning
        - complex: Strategic planning, deep analysis, creative tasks

        Routes to:
        - simple -> gamma (cheapest, fastest)
        - moderate -> beta (balanced)
        - complex -> alpha (most capable)

        Args:
            message: User message

        Returns:
            Complexity level: "simple" | "moderate" | "complex"
        """
        # Use utility LLM for fast classification
        prompt = f"""Classify the complexity of this user query.

Query: {message}

Complexity levels:
- simple: Factual questions, greetings, basic info
- moderate: Analysis, comparisons, multi-step tasks
- complex: Strategic planning, creative work, deep analysis

Return ONLY one word: simple, moderate, or complex"""

        response = await self.utility_llm.generate(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=10,
            temperature=0.0,
        )

        complexity = response.content.strip().lower()

        if complexity not in ["simple", "moderate", "complex"]:
            # Default to moderate if unclear
            complexity = "moderate"

        return complexity

    async def _index_messages(
        self,
        conversation_id: UUID,
        user_id: str,
        user_message: str,
        assistant_message: str,
    ) -> None:
        """
        Index user and assistant messages with metadata and embeddings.

        Args:
            conversation_id: Conversation ID
            user_id: User identifier
            user_message: User's message content
            assistant_message: Assistant's response content
        """
        try:
            # Index user message
            await self.message_indexer.index_message(
                session=self.db_session,
                message_id=uuid.uuid4(),
                conversation_id=conversation_id,
                user_id=user_id,
                role="user",
                content=user_message,
            )
            logger.info(f"[Agent] ✓ User message indexed")

            # Index assistant message
            await self.message_indexer.index_message(
                session=self.db_session,
                message_id=uuid.uuid4(),
                conversation_id=conversation_id,
                user_id=user_id,
                role="assistant",
                content=assistant_message,
            )
            logger.info(f"[Agent] ✓ Assistant message indexed")

        except Exception as e:
            # Don't fail the request if indexing fails
            logger.error(f"[Agent] ✗ Message indexing failed: {e}", exc_info=True)

    async def shutdown(self) -> None:
        """
        Gracefully shutdown agent and cleanup resources.

        Call this when done using the agent.
        """
        if self.db_session:
            await self.db_session.close()

        await redis_manager.disconnect()

        self._initialized = False

    def _get_system_prompt(self) -> str:
        """
        Get base system prompt for the agent.

        Returns:
            System prompt string
        """
        return """You are skillgraph, a helpful AI assistant with access to specialized skills.

You use a skills-based architecture to solve problems:
- Skills are high-level capabilities (not low-level tools)
- You select relevant skills based on the user's query
- You coordinate multiple skills when needed
- You learn from feedback to improve over time

Be helpful, accurate, and concise. Use skills when appropriate."""

    # ═══════════════════════════════════════════════════════════════
    # SKILL MODE METHODS (Interactive Skills)
    # ═══════════════════════════════════════════════════════════════

    async def _check_conversation_mode(
        self,
        conversation_id: UUID
    ) -> tuple[str, Optional[str]]:
        """
        Check current conversation mode.

        Returns:
            (mode, active_skill_name)
            - mode: "agent" or "skill"
            - active_skill_name: Name of controlling skill if in skill mode
        """
        conversation = await self.conversation_manager.get_conversation(conversation_id)
        mode = conversation.get("mode", "agent")
        active_skill = conversation.get("active_skill")
        logger.info(f"[CONV_MODE_CHECK] conversation_id={conversation_id}, mode={mode}, active_skill={active_skill}")
        return mode, active_skill

    async def _enter_skill_mode(
        self,
        conversation_id: UUID,
        skill_name: str
    ) -> None:
        """
        Enter skill mode - skill takes control of conversation.

        Args:
            conversation_id: Conversation ID
            skill_name: Name of skill taking control
        """
        from sqlalchemy import update
        from .database.models import Conversation
        from datetime import datetime

        logger.info(f"[SKILL_MODE] 🎯 Entering skill mode: {skill_name}")

        await self.db_session.execute(
            update(Conversation)
            .where(Conversation.id == conversation_id)
            .values(
                mode="skill",
                active_skill=skill_name,
                skill_session_started=datetime.utcnow(),
                skill_turn_count=0
            )
        )
        await self.db_session.commit()

        # Invalidate Redis cache so next message gets updated mode
        if self.conversation_manager and self.conversation_manager.redis_cache:
            try:
                await self.conversation_manager.redis_cache.invalidate_conversation(conversation_id)
                logger.info(f"[SKILL_MODE]   ✓ Invalidated Redis cache for conversation")
            except Exception as e:
                logger.warning(f"[SKILL_MODE]   ⚠ Failed to invalidate Redis cache: {e}")

        # Verify the update
        from sqlalchemy import select
        result = await self.db_session.execute(
            select(Conversation.mode, Conversation.active_skill)
            .where(Conversation.id == conversation_id)
        )
        row = result.first()
        logger.info(f"[SKILL_MODE]   ✓ Skill mode activated")
        logger.info(f"[SKILL_MODE]   ✓ Verified DB: mode={row[0]}, active_skill={row[1]}")

    async def _exit_skill_mode(
        self,
        conversation_id: UUID,
        summary: Optional[str] = None
    ) -> None:
        """
        Exit skill mode - return control to agent.

        Args:
            conversation_id: Conversation ID
            summary: Optional summary of what happened during skill mode
        """
        from sqlalchemy import update
        from .database.models import Conversation

        conversation = await self.conversation_manager.get_conversation(conversation_id)
        skill_name = conversation.get("active_skill")
        turn_count = conversation.get("skill_turn_count", 0)

        logger.info(f"[SKILL_MODE] 🎯 Exiting skill mode: {skill_name}")
        logger.info(f"[SKILL_MODE]   Turn count: {turn_count}")
        if summary:
            logger.info(f"[SKILL_MODE]   Summary: {summary}")

        await self.db_session.execute(
            update(Conversation)
            .where(Conversation.id == conversation_id)
            .values(
                mode="agent",
                active_skill=None,
                skill_session_started=None,
                skill_turn_count=0
            )
        )
        await self.db_session.commit()

        # Invalidate Redis cache so next message gets updated mode
        if self.conversation_manager and self.conversation_manager.redis_cache:
            try:
                await self.conversation_manager.redis_cache.invalidate_conversation(conversation_id)
                logger.info(f"[SKILL_MODE]   ✓ Invalidated Redis cache for conversation")
            except Exception as e:
                logger.warning(f"[SKILL_MODE]   ⚠ Failed to invalidate Redis cache: {e}")

        logger.info(f"[SKILL_MODE]   ✓ Returned to agent mode")

    async def _increment_skill_turn(
        self,
        conversation_id: UUID
    ) -> int:
        """
        Increment skill turn counter.

        Returns:
            New turn count
        """
        from sqlalchemy import update, select
        from .database.models import Conversation

        result = await self.db_session.execute(
            select(Conversation.skill_turn_count)
            .where(Conversation.id == conversation_id)
        )
        current_count = result.scalar() or 0
        new_count = current_count + 1

        await self.db_session.execute(
            update(Conversation)
            .where(Conversation.id == conversation_id)
            .values(skill_turn_count=new_count)
        )
        await self.db_session.commit()

        return new_count

    async def _update_assistant_message_with_skill_result(
        self,
        message_id: UUID,
        skill_name: str,
        content: str,
        state: dict,
        turn: int,
        render_type: str = None,
        data: dict = None
    ) -> None:
        """
        Update an existing assistant message with skill result data.

        This is used when we already have a message placeholder created by
        create_message_thread(), and we just need to fill it with skill data.
        """
        from sqlalchemy import update
        from .database.models import Message
        from datetime import datetime

        # Build extra_metadata for frontend re-rendering
        extra_metadata = {
            "type": "skill_result",
            "skill_name": skill_name,
            "render_type": render_type or "default",
            "data": data or {},
            "cached": False,
            "timestamp": datetime.utcnow().isoformat()
        } if render_type or data else None

        # Update the existing message
        await self.db_session.execute(
            update(Message)
            .where(Message.id == message_id)
            .values(
                content=content,
                sender_type="skill",
                skill_name=skill_name,
                skill_turn=turn,
                skill_state=state,
                extra_metadata=extra_metadata,
                status="completed",
                completed_at=datetime.utcnow()
            )
        )
        await self.db_session.commit()

        logger.info(f"[SKILL_MODE]   ✓ Updated assistant message with skill result (turn {turn})")

    async def _save_skill_message(
        self,
        conversation_id: UUID,
        user_id: UUID,
        skill_name: str,
        content: str,
        state: dict,
        turn: int,
        render_type: str = None,
        data: dict = None
    ) -> UUID:
        """
        Save a message from skill mode.

        Args:
            conversation_id: Conversation ID
            user_id: User ID (required for DB constraint)
            skill_name: Name of skill
            content: Message content
            state: Skill state (preserved for next turn)
            turn: Turn number
            render_type: Render type for frontend (e.g., "skillgraph", "event_booking")
            data: Skill result data for frontend rendering

        Returns:
            Message ID
        """
        from .database.models import Message
        from uuid import uuid4
        from datetime import datetime

        message_id = uuid4()

        # Build extra_metadata for frontend re-rendering
        extra_metadata = {
            "type": "skill_result",
            "skill_name": skill_name,
            "render_type": render_type or "default",
            "data": data or {},
            "cached": False,
            "timestamp": datetime.utcnow().isoformat()
        } if render_type or data else None

        message = Message(
            id=message_id,
            conversation_id=conversation_id,
            user_id=user_id,  # Use actual user_id
            role="assistant",
            content=content,
            sender_type="skill",
            skill_name=skill_name,
            skill_turn=turn,
            skill_state=state,
            extra_metadata=extra_metadata,
            thread_index=turn,
            status="completed",
            created_at=datetime.utcnow(),
            completed_at=datetime.utcnow()
        )

        self.db_session.add(message)
        await self.db_session.commit()

        logger.info(f"[SKILL_MODE]   ✓ Saved skill message (turn {turn})")

        return message_id

    async def _check_skill_mode_entry(
        self,
        conversation_id: UUID,
        query: str,
        context: dict
    ) -> Optional[dict]:
        """
        Check if any interactive skill wants to enter skill mode.

        Args:
            conversation_id: Conversation ID
            query: User query
            context: Conversation context

        Returns:
            Skill initialization result if skill mode activated, None otherwise
        """
        from .skills.interactive_skill import InteractiveSkill

        logger.info(f"[SKILL_MODE] Checking for skill mode entry...")

        # Check all interactive skills
        for skill in self.skill_registry.get_all():
            if not isinstance(skill, InteractiveSkill):
                continue

            # Ask skill if it should take control
            should_enter = await skill.should_enter_skill_mode(query, context)

            if should_enter:
                logger.info(f"[SKILL_MODE] 🎯 Skill '{skill.name}' requesting control")

                # Check strategy requirement
                conversation = await self.conversation_manager.get_conversation(conversation_id)
                current_strategy = conversation.get("strategy", "lightweight")

                if skill.strategy_requirement == "detailed" and current_strategy != "detailed":
                    logger.info(f"[SKILL_MODE]   Upgrading strategy: lightweight → detailed")
                    from sqlalchemy import update
                    from .database.models import Conversation
                    await self.db_session.execute(
                        update(Conversation)
                        .where(Conversation.id == conversation_id)
                        .values(strategy="detailed")
                    )
                    await self.db_session.commit()

                # Initialize session
                result = await skill.initialize_session(query, context)

                # Enter skill mode
                await self._enter_skill_mode(conversation_id, skill.name)

                # Save initial skill message
                if not result.get("done"):
                    await self._save_skill_message(
                        conversation_id=conversation_id,
                        user_id=context.get("user_id"),
                        skill_name=skill.name,
                        content=result.get("response") or result.get("prompt", ""),
                        state=result.get("state", {}),
                        turn=1,
                        render_type=result.get("render_type", skill.render_type),
                        data=result.get("data") or result.get("render")
                    )
                    await self._increment_skill_turn(conversation_id)

                return result

        logger.info(f"[SKILL_MODE]   No skill requested control")
        return None

    async def _handle_skill_turn(
        self,
        conversation_id: UUID,
        user_id: str,
        user_input: str,
        skill_name: str
    ) -> AsyncGenerator[str, None]:
        """
        Handle one turn in skill mode.

        Args:
            conversation_id: Conversation ID
            user_id: User ID
            user_input: User's response
            skill_name: Name of active skill

        Yields:
            SSE-formatted messages
        """
        from .conversation.message_types import MessageStart, SkillResultMessage, MessageDone, TextChunk
        from datetime import datetime
        import json

        logger.info(f"[SKILL_MODE] Handling skill turn: {skill_name}")
        logger.info(f"[SKILL_MODE]   User input: {user_input}")

        # 1. Save user message and get assistant message ID
        from .conversation.thread_manager import ThreadManager
        from uuid import UUID as UUIDType
        from .database.models import Message as MessageModel
        thread_manager = ThreadManager(self.db_session)
        try:
            user_id_uuid = UUIDType(user_id) if isinstance(user_id, str) else user_id
        except (ValueError, TypeError):
            user_id_uuid = user_id

        user_msg_id, assistant_msg_id = await thread_manager.create_message_thread(
            conversation_id, user_id_uuid, user_input
        )
        logger.info(f"[SKILL_MODE]   ✓ User message saved: {user_msg_id}")
        logger.info(f"[SKILL_MODE]   ✓ Assistant message placeholder: {assistant_msg_id}")

        # 2. Get active skill
        skill = self.skill_registry.get(skill_name)
        if not skill or not skill.interactive:
            # Invalid state - exit skill mode
            logger.error(f"[SKILL_MODE]   ✗ Invalid skill or not interactive: {skill_name}")
            yield f"data: {json.dumps({'type': 'error', 'content': 'Skill mode error'})}\n\n"
            await self._exit_skill_mode(conversation_id)
            return

        # 3. Get current state from last skill message
        from sqlalchemy import select
        from .database.models import Message

        result = await self.db_session.execute(
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .where(Message.skill_name == skill_name)
            .order_by(Message.created_at.desc())
            .limit(1)
        )
        last_skill_msg = result.scalar_one_or_none()
        state = last_skill_msg.skill_state if last_skill_msg else {}

        # 4. Get conversation for context
        conversation = await self.conversation_manager.get_conversation(conversation_id)
        turn_count = conversation.get("skill_turn_count", 0)

        # Check max turns
        if turn_count >= skill.max_turns:
            logger.warning(f"[SKILL_MODE]   Max turns ({skill.max_turns}) reached, forcing exit")
            yield f"data: {json.dumps({'type': 'chunk', 'content': 'Session timeout. Let me know if you need anything else!'})}\n\n"
            await self._exit_skill_mode(conversation_id, summary="Max turns reached")
            return

        # 5. Handle turn
        logger.info(f"[SKILL_MODE]   Calling skill.handle_turn() with llm_client: {self.llm_router is not None}")
        turn_result = await skill.handle_turn(
            user_input=user_input,
            state=state,
            context={
                "conversation_id": conversation_id,
                "user_id": user_id,
                "message_id": assistant_msg_id,  # For token tracking
                "llm_client": self.llm_router
            }
        )

        # 6. Update assistant message with skill result
        new_turn = await self._increment_skill_turn(conversation_id)
        await self._update_assistant_message_with_skill_result(
            message_id=assistant_msg_id,
            skill_name=skill_name,
            content=turn_result.get("response") or turn_result.get("prompt", ""),
            state=turn_result.get("state", {}),
            turn=new_turn,
            render_type=turn_result.get("render_type", skill.render_type),
            data=turn_result.get("data") or turn_result.get("render")
        )

        # 7. Yield response
        # Always yield as skill_result for consistency with initial entry
        yield f"data: {json.dumps({
            'type': 'skill_result',
            'skill_name': skill_name,
            'render_type': turn_result.get('render_type', skill.render_type),
            'data': turn_result.get('data') or turn_result.get('render', {}),
            'message_number': 1,
            'cached': False,
            'timestamp': datetime.utcnow().isoformat()
        })}\n\n"

        # 7. Check if done
        if turn_result.get("done"):
            summary = turn_result.get("summary", "Skill workflow completed")
            logger.info(f"[SKILL_MODE]   ✓ Workflow complete: {summary}")
            await self._exit_skill_mode(conversation_id, summary=summary)

            # Send a friendly completion message from the agent
            completion_msg = f"All set! {summary}"
            yield f"data: {json.dumps({'type': 'chunk', 'content': completion_msg})}\n\n"

            # Send done message
            done_msg = MessageDone(message_number=1)
            yield f"data: {json.dumps(_message_to_frontend_dict(done_msg))}\n\n"
        else:
            # Continue skill mode
            done_msg = MessageDone(message_number=1)
            yield f"data: {json.dumps(_message_to_frontend_dict(done_msg))}\n\n"

    async def __aenter__(self):
        """Async context manager entry."""
        await self.initialize()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        await self.shutdown()


# Convenience function for quick agent creation
async def create_agent(config_path: str = "agent.config.yml") -> Agent:
    """
    Create and initialize an agent.

    Args:
        config_path: Path to config file

    Returns:
        Initialized Agent instance

    Usage:
        ```python
        agent = await create_agent("agent.config.yml")
        response = await agent.chat(user_id="user_123", message="Hello!")
        await agent.shutdown()
        ```
    """
    agent = Agent(config_path=config_path)
    await agent.initialize()
    return agent
