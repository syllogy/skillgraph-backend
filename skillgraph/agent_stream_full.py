"""
FULL STREAMING IMPLEMENTATION - To replace agent.stream()

This implementation keeps ALL features while adding true streaming:
✅ Subject-Object analysis
✅ Conversation history
✅ Skill execution
✅ Caching
✅ LLM Router
✅ True LLM streaming
"""

async def stream(
    self,
    user_id: str,
    message: str,
    conversation_id: Optional[UUID] = None,
    context: Optional[Dict[str, Any]] = None,
) -> AsyncGenerator[str, None]:
    """
    Process user message and stream response with ALL FEATURES.

    Args:
        user_id: User ID
        message: User message
        conversation_id: Optional conversation ID
        context: Optional additional context

    Yields:
        Response chunks (strings) in real-time as LLM generates
    """
    if not self._initialized:
        raise RuntimeError("Agent not initialized. Call initialize() first.")

    logger.info(f"[AGENT-STREAM] ═══════════════════════════════")
    logger.info(f"[AGENT-STREAM] user_id={user_id}, message={message[:50]}...")

    # Create conversation if needed
    if conversation_id is None:
        conversation_id = await self.conversation_manager.create_conversation(
            user_id=user_id, title=message[:50]
        )

    full_response = ""

    try:
        # STEP 1: Skill Routing & Execution (KEEP!)
        logger.info(f"[AGENT-STREAM] Step 1: Skills")
        skill_results = []
        skills_used = []

        selected_skills = await self.skill_router.route(query=message, context=context or {})

        if selected_skills:
            tools_dict = self.tool_registry.get_all()
            for skill in selected_skills:
                skill_name = skill.name if hasattr(skill, 'name') else str(skill)
                if skill:
                    try:
                        result = await skill.execute_with_guardrails(
                            query=message, context=context or {},
                            llm=self.utility_llm, tools=tools_dict
                        )
                        skill_results.append({"skill": skill_name, "result": result})
                        if result.get("success"):
                            skills_used.append(skill_name)
                    except Exception as e:
                        logger.error(f"[AGENT-STREAM] Skill error: {e}")

        # STEP 2: Build Full Context (KEEP Subject-Object + History!)
        logger.info(f"[AGENT-STREAM] Step 2: Context")

        from .conversation.thread_manager import ThreadManager
        thread_manager = ThreadManager(self.db_session)
        user_msg_id, assistant_msg_id = await thread_manager.create_message_thread(
            conversation_id, user_id, message
        )

        # Subject-Object analysis (KEEP!)
        subject, current_object = await self.conversation_manager.subject_object_manager.analyze_and_update(
            conversation_id, message, context or {}
        )

        # Update snapshots
        await thread_manager.update_message_snapshots(user_msg_id, subject, current_object)
        await thread_manager.update_message_snapshots(assistant_msg_id, subject, current_object)

        # Get conversation history (KEEP!)
        conversation_history = await self.conversation_manager._get_conversation_history(
            conversation_id, limit=20, exclude_message_id=user_msg_id
        )

        # Check cache
        subject_hash, object_hash = self.conversation_manager.subject_object_manager.compute_state_hash(
            subject, current_object
        )
        use_cache, cache_reason = await self.conversation_manager.cache_manager.should_use_cache(
            conversation_id, self.primary_llm.provider, subject_hash, object_hash
        )

        # Build prompt with ALL features
        messages = self.conversation_manager.prompt_builder.build_prompt(
            user_message=message,
            subject=subject,
            current_object=current_object,
            conversation_history=conversation_history,
            use_cache=use_cache,
            skill_results=skill_results,
        )

        # STEP 3: LLM Router (KEEP!)
        logger.info(f"[AGENT-STREAM] Step 3: LLM Routing")
        if self.llm_router:
            complexity = await self.llm_router.classify_complexity(message, context)
            selected_llm = self.llm_router.route(complexity=complexity)
            logger.info(f"[AGENT-STREAM] {complexity} → {selected_llm.model}")
        else:
            selected_llm = self.primary_llm
            complexity = "medium"

        # STEP 4: TRUE STREAMING!
        logger.info(f"[AGENT-STREAM] Step 4: Streaming")
        async for chunk in selected_llm.generate_stream(
            messages=messages, temperature=0.7, max_tokens=4096
        ):
            full_response += chunk
            yield chunk

        # STEP 5: Finalize message
        logger.info(f"[AGENT-STREAM] Step 5: Finalize")
        await thread_manager.update_assistant_message(
            assistant_msg_id, full_response, "completed", subject, current_object
        )

        # Update cache & timestamp
        await self.conversation_manager.cache_manager.update_cache_state(
            conversation_id, self.primary_llm.provider, subject_hash, object_hash
        )
        await self.conversation_manager._update_conversation_timestamp(conversation_id)

        logger.info(f"[AGENT-STREAM] ✓ Complete")

    except Exception as e:
        logger.error(f"[AGENT-STREAM] ✗ Error: {e}", exc_info=True)
        raise
