"""
Conversation Endpoints

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""
from fastapi import APIRouter, HTTPException, Depends
from fastapi.responses import StreamingResponse
from uuid import UUID, uuid4
from typing import List
import logging
import json

from ..schemas.requests import CreateConversationRequest, SendMessageRequest
from ..schemas.responses import ConversationResponse, MessageResponse, ChatResponse
from ..dependencies import get_agent, get_current_user

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("/conversations", response_model=ConversationResponse)
async def create_conversation(
    request: CreateConversationRequest,
    user_id: str = Depends(get_current_user),
    agent = Depends(get_agent)
):
    """
    Create a new conversation.

    Creates a new conversation with the specified strategy.
    """
    try:
        # Create conversation using agent
        conversation_id = await agent.conversation_manager.create_conversation(
            user_id=user_id,
            title=request.title or "New Conversation"
        )

        # Get conversation details from database
        from ...database.models import Conversation
        from sqlalchemy import select

        stmt = select(Conversation).where(Conversation.id == conversation_id)
        result = await agent.db_session.execute(stmt)
        conversation = result.scalar_one()

        return ConversationResponse(
            id=conversation.id,
            user_id=str(conversation.user_id),
            title=conversation.title,
            strategy=conversation.strategy,
            created_at=conversation.created_at,
            updated_at=conversation.updated_at
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to create conversation: {str(e)}")


@router.post("/conversations/{conversation_id}/messages", response_model=ChatResponse)
async def send_message(
    conversation_id: UUID,
    request: SendMessageRequest,
    user_id: str = Depends(get_current_user),
    agent = Depends(get_agent)
):
    """
    Send a message and get response (non-streaming).

    Processes the user's message and returns the agent's response.
    """
    logger.info(f"[API] POST /conversations/{conversation_id}/messages")
    logger.info(f"[API]   user_id: {user_id}")
    logger.info(f"[API]   message: {request.message[:100]}{'...' if len(request.message) > 100 else ''}")
    logger.info(f"[API]   context: {request.context}")

    try:
        # Send message through agent
        logger.info(f"[API]   Calling agent.chat()")
        response = await agent.chat(
            user_id=user_id,
            message=request.message,
            conversation_id=conversation_id,
            context=request.context
        )
        logger.info(f"[API]   ✓ Response received from agent")
        logger.info(f"[API]   Response keys: {list(response.keys())}")

        return ChatResponse(**response)

    except Exception as e:
        logger.error(f"[API]   ✗ Error processing message: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to process message: {str(e)}")


@router.post("/conversations/{conversation_id}/messages/stream")
async def send_message_stream(
    conversation_id: UUID,
    request: SendMessageRequest,
    user_id: str = Depends(get_current_user),
    agent = Depends(get_agent)
):
    """
    Send a message and stream the response with multi-message support.

    Processes the user's message and streams the agent's response in real-time.
    Returns Server-Sent Events (SSE) stream with typed messages:
    - MessageStart: Signals start of new message
    - TextChunk: Streaming text content
    - SkillResultMessage: Structured skill results for direct rendering
    - MessageDone: Signals completion of message
    """
    logger.info(f"[API] POST /conversations/{conversation_id}/messages/stream")
    logger.info(f"[API]   user_id: {user_id}")
    logger.info(f"[API]   message: {request.message[:100]}{'...' if len(request.message) > 100 else ''}")

    async def event_generator():
        """Generate Server-Sent Events for multi-message streaming."""
        try:
            # Stream response from agent (now yields SSE-formatted messages)
            async for chunk in agent.stream(
                user_id=user_id,
                message=request.message,
                conversation_id=conversation_id,
                context=request.context
            ):
                # Agent now yields pre-formatted SSE messages like:
                # "data: {\"type\": \"message_start\", ...}\n\n"
                # Just pass through directly
                if chunk.startswith("data: "):
                    # Already SSE formatted from agent
                    yield chunk
                else:
                    # Legacy string chunks - wrap in old format for compatibility
                    yield f"data: {json.dumps({'chunk': chunk})}\n\n"

            # Auto-name conversation from first message
            from ...database.models import Conversation
            from sqlalchemy import select, update

            # Check if conversation has default title
            result = await agent.db_session.execute(
                select(Conversation).where(Conversation.id == conversation_id)
            )
            conv = result.scalar_one_or_none()

            if conv and (not conv.title or conv.title == "new conversation"):
                # Set title to first 50 chars of user message
                title = request.message[:50]
                if len(request.message) > 50:
                    title += "..."

                await agent.db_session.execute(
                    update(Conversation)
                    .where(Conversation.id == conversation_id)
                    .values(title=title)
                )
                await agent.db_session.commit()
                logger.info(f"[API] Auto-named conversation: {title}")

            # Send completion event
            yield f"data: {json.dumps({'done': True})}\n\n"

        except Exception as e:
            logger.error(f"[API] Error streaming message: {e}", exc_info=True)
            # Send error event
            yield f"data: {json.dumps({'error': str(e)})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # Disable nginx buffering
        }
    )


@router.get("/conversations/{conversation_id}/messages", response_model=List[MessageResponse])
async def get_messages(
    conversation_id: UUID,
    limit: int = 50,
    user_id: str = Depends(get_current_user),
    agent = Depends(get_agent)
):
    """
    Get conversation history.

    Retrieves messages from a conversation.
    """
    try:
        messages = await agent.conversation_manager.get_conversation_history(
            conversation_id=conversation_id,
            limit=limit
        )

        return [
            MessageResponse(
                id=msg["id"] if isinstance(msg["id"], UUID) else UUID(msg["id"]),
                conversation_id=conversation_id,
                role=msg["role"],
                content=msg["content"],
                status=msg["status"],
                created_at=msg["created_at"],
                completed_at=msg.get("completed_at"),
                extra_metadata=msg.get("extra_metadata")
            )
            for msg in messages
        ]

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get messages: {str(e)}")


@router.get("/conversations", response_model=List[ConversationResponse])
async def list_conversations(
    user_id: str = Depends(get_current_user),
    agent = Depends(get_agent),
    limit: int = 50
):
    """
    List user's conversations.

    Returns all conversations for the current user.
    """
    try:
        from ...database.models import Conversation
        from sqlalchemy import select, desc

        stmt = (
            select(Conversation)
            .where(Conversation.user_id == user_id)
            .order_by(desc(Conversation.updated_at))
            .limit(limit)
        )

        result = await agent.db_session.execute(stmt)
        conversations = result.scalars().all()

        return [
            ConversationResponse(
                id=conv.id,
                user_id=str(conv.user_id),
                title=conv.title,
                strategy=conv.strategy,
                created_at=conv.created_at,
                updated_at=conv.updated_at
            )
            for conv in conversations
        ]

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list conversations: {str(e)}")


@router.delete("/conversations/{conversation_id}")
async def delete_conversation(
    conversation_id: UUID,
    user_id: str = Depends(get_current_user),
    agent = Depends(get_agent)
):
    """
    Delete a conversation.

    Soft-delete a conversation (marks as inactive).
    """
    try:
        from ...database.models import Conversation
        from sqlalchemy import update

        stmt = (
            update(Conversation)
            .where(
                Conversation.id == conversation_id,
                Conversation.user_id == user_id
            )
            .values(is_active=False)
        )

        await agent.db_session.execute(stmt)
        await agent.db_session.commit()

        return {"status": "deleted", "conversation_id": str(conversation_id)}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to delete conversation: {str(e)}")


@router.get("/conversations/{conversation_id}/token-usage")
async def get_conversation_token_usage(
    conversation_id: UUID,
    user_id: str = Depends(get_current_user),
    agent = Depends(get_agent)
):
    """
    Get aggregated token usage for a conversation.

    Returns total input, output, cache read, cache write tokens, cost, and API call count.
    Also includes model-wise breakup.
    """
    try:
        from ...utils.token_tracker import TokenTracker

        tracker = TokenTracker(agent.db_session)

        # Get usage summary for this conversation
        from ...database.models import TokenUsage
        from sqlalchemy import select, func

        # Overall totals
        result = await agent.db_session.execute(
            select(
                func.sum(TokenUsage.input_tokens).label("total_input"),
                func.sum(TokenUsage.output_tokens).label("total_output"),
                func.sum(TokenUsage.cache_creation_tokens).label("total_cache_write"),
                func.sum(TokenUsage.cache_read_tokens).label("total_cache_read"),
                func.sum(TokenUsage.total_cost).label("total_cost"),
                func.count(TokenUsage.id).label("total_calls"),
            ).where(
                TokenUsage.conversation_id == conversation_id
            )
        )

        row = result.one()

        # Model-wise breakup
        model_result = await agent.db_session.execute(
            select(
                TokenUsage.provider,
                TokenUsage.model,
                func.sum(TokenUsage.input_tokens).label("input_tokens"),
                func.sum(TokenUsage.output_tokens).label("output_tokens"),
                func.sum(TokenUsage.cache_creation_tokens).label("cache_write_tokens"),
                func.sum(TokenUsage.cache_read_tokens).label("cache_read_tokens"),
                func.sum(TokenUsage.total_cost).label("cost"),
                func.count(TokenUsage.id).label("calls"),
            ).where(
                TokenUsage.conversation_id == conversation_id
            ).group_by(TokenUsage.provider, TokenUsage.model)
        )

        models = []
        for model_row in model_result:
            models.append({
                "provider": model_row.provider,
                "model": model_row.model,
                "input_tokens": model_row.input_tokens or 0,
                "output_tokens": model_row.output_tokens or 0,
                "cache_write_tokens": model_row.cache_write_tokens or 0,
                "cache_read_tokens": model_row.cache_read_tokens or 0,
                "cost": float(model_row.cost or 0),
                "calls": model_row.calls or 0,
            })

        return {
            "conversation_id": str(conversation_id),
            "total_input_tokens": row.total_input or 0,
            "total_output_tokens": row.total_output or 0,
            "total_cache_write_tokens": row.total_cache_write or 0,
            "total_cache_read_tokens": row.total_cache_read or 0,
            "total_cost_usd": float(row.total_cost or 0),
            "total_api_calls": row.total_calls or 0,
            "models": models,
        }

    except Exception as e:
        logger.error(f"[API] Failed to get token usage: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to get token usage: {str(e)}")
