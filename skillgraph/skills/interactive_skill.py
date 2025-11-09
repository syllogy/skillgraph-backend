"""
Interactive Skill Base Class - For multi-turn skill workflows

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""

from abc import abstractmethod
from typing import Any, Optional

from .base import BaseSkill
from ..llm.base import BaseLLM


class InteractiveSkill(BaseSkill):
    """
    Base class for multi-turn interactive skills (Skill Mode).

    Interactive skills can take control of the conversation for complex multi-step workflows
    like booking tickets, completing forms, or guided configuration.

    When a skill enters "skill mode":
    1. The skill controls the conversation flow
    2. The skill asks questions and validates responses
    3. The agent steps back until the skill signals completion
    4. User doesn't know control has switched (seamless UX)

    Subclasses must implement:
    - should_enter_skill_mode(): Decide when to take control
    - initialize_session(): Start skill mode workflow
    - handle_turn(): Process each user response
    - validate_exit(): Check if workflow can safely exit

    Example:
        class TicketBookingSkill(InteractiveSkill):
            async def should_enter_skill_mode(self, query, context):
                return "book" in query.lower() and "ticket" in query.lower()

            async def initialize_session(self, query, context):
                # Start booking workflow
                event = await self._search_event(query)
                return {
                    "done": False,
                    "prompt": f"Found: {event['name']}. Book this?",
                    "render": {"type": "event_confirmation", "event": event},
                    "state": {"step": "confirm_event", "event": event}
                }

            async def handle_turn(self, user_input, state, context):
                # Handle each step of the workflow
                step = state["step"]
                if step == "confirm_event":
                    return await self._handle_confirmation(user_input, state)
                elif step == "select_seats":
                    return await self._handle_seat_selection(user_input, state)
                # ... more steps
    """

    def __init__(
        self,
        name: str,
        description: str,
        max_turns: int = 10,
        strategy_requirement: str = "detailed",
        render_type: Optional[str] = None,
        **metadata: Any
    ):
        """
        Initialize interactive skill.

        Args:
            name: Unique skill identifier
            description: What this skill does
            max_turns: Maximum turns allowed in skill mode (default: 10)
            strategy_requirement: Strategy needed ("lightweight", "detailed", "auto")
                Default: "detailed" - interactive workflows typically need detailed mode
            render_type: Frontend render type for skill UI
            metadata: Additional skill metadata (use_cases, keywords, etc.)
        """
        super().__init__(
            name=name,
            description=description,
            render_mode="skill_result",  # Interactive skills use skill_result mode
            render_type=render_type or f"{name}_workflow",
            interactive=True,
            max_turns=max_turns,
            strategy_requirement=strategy_requirement,
            **metadata
        )

    @abstractmethod
    async def should_enter_skill_mode(
        self,
        query: str,
        context: dict[str, Any]
    ) -> bool:
        """
        Decide if this skill should take control of the conversation.

        This is called during intent analysis to check if the user's query
        should trigger skill mode for this skill.

        Args:
            query: User's query
            context: Conversation context
                - conversation_id: Current conversation ID
                - user_id: Current user ID
                - history: Recent message history
                - strategy: Current conversation strategy

        Returns:
            True if skill should enter skill mode, False otherwise

        Example:
            # Booking skill
            query_lower = query.lower()
            return ("book" in query_lower or "buy" in query_lower) and \
                   ("ticket" in query_lower or "event" in query_lower)
        """
        pass

    @abstractmethod
    async def initialize_session(
        self,
        query: str,
        context: dict[str, Any]
    ) -> dict[str, Any]:
        """
        Initialize skill mode session.

        This is called when skill mode starts. Set up the initial workflow state
        and return the first prompt/UI for the user.

        Args:
            query: User's query that triggered skill mode
            context: Conversation context

        Returns:
            {
                "done": bool,  # True if workflow completes immediately
                "mode": "skill_mode",  # Signal skill mode to agent
                "prompt": str,  # First question/message to user
                "render": dict,  # Optional: UI components for frontend
                    {
                        "type": str,  # UI component type
                        ...  # Component-specific data
                    }
                "state": dict,  # Initial workflow state (preserved across turns)
                    {
                        "step": str,  # Current workflow step
                        ...  # Step-specific data
                    }
                "force_detailed": bool,  # Optional: Force strategy upgrade
                "summary": str  # Optional: Summary if done=True
            }

        Example:
            event = await self._search_event(query)
            if not event:
                return {
                    "done": True,
                    "prompt": "Sorry, couldn't find that event",
                    "state": {}
                }

            return {
                "done": False,
                "mode": "skill_mode",
                "prompt": f"Found: {event['name']} on {event['date']}. Book this?",
                "render": {
                    "type": "event_confirmation",
                    "event": event,
                    "buttons": ["Yes", "No", "Show more details"]
                },
                "state": {
                    "step": "confirm_event",
                    "event": event
                },
                "force_detailed": True
            }
        """
        pass

    @abstractmethod
    async def handle_turn(
        self,
        user_input: str,
        state: dict[str, Any],
        context: dict[str, Any]
    ) -> dict[str, Any]:
        """
        Handle one turn in the skill mode workflow.

        This is called for each user response during skill mode. Process the input,
        update state, and return the next prompt/UI or signal completion.

        Args:
            user_input: User's response
            state: Current workflow state (from previous turn or initialize_session)
            context: Conversation context

        Returns:
            {
                "done": bool,  # True when workflow is complete
                "prompt": str,  # Next question or final message
                "render": dict,  # Optional: UI components for this turn
                "state": dict,  # Updated workflow state
                "summary": str,  # Required when done=True - summary for agent
                "error": str  # Optional: Error message if something went wrong
            }

        Example:
            step = state["step"]

            if step == "confirm_event":
                if user_input.lower() in ["yes", "y", "confirm"]:
                    # Move to seat selection
                    return {
                        "done": False,
                        "prompt": "How many tickets do you need?",
                        "render": {
                            "type": "number_input",
                            "label": "Number of tickets",
                            "min": 1,
                            "max": 10
                        },
                        "state": {
                            **state,
                            "step": "select_quantity"
                        }
                    }
                else:
                    # User cancelled
                    return {
                        "done": True,
                        "prompt": "Booking cancelled. Let me know if you need anything else!",
                        "state": state,
                        "summary": "User cancelled ticket booking"
                    }

            elif step == "select_quantity":
                quantity = int(user_input)
                # Calculate total and move to payment
                total = quantity * state["event"]["price"]
                return {
                    "done": False,
                    "prompt": f"Total: ${total}. How would you like to pay?",
                    "render": {
                        "type": "payment_options",
                        "amount": total,
                        "options": ["Credit Card", "PayPal", "Apple Pay"]
                    },
                    "state": {
                        **state,
                        "step": "payment",
                        "quantity": quantity,
                        "total": total
                    }
                }

            elif step == "payment":
                # Process payment and complete
                return {
                    "done": True,
                    "prompt": f"Payment confirmed! Booked {state['quantity']} tickets.",
                    "state": state,
                    "summary": f"Successfully booked {state['quantity']} tickets for {state['event']['name']}"
                }
        """
        pass

    async def validate_exit(
        self,
        state: dict[str, Any]
    ) -> tuple[bool, str]:
        """
        Validate if skill can safely exit skill mode.

        This is called before exiting skill mode to ensure the workflow is in a safe state.
        Override if you need custom validation logic.

        Args:
            state: Current workflow state

        Returns:
            (can_exit, reason)
            - can_exit: True if safe to exit
            - reason: Explanation (for logging/debugging)

        Example:
            if state.get("step") == "payment_processing":
                return False, "Cannot exit during payment processing"
            return True, "Workflow completed"
        """
        return True, "Workflow completed"

    # Optional: Override these from BaseSkill if needed for skill mode

    async def is_relevant(
        self,
        query: str,
        context: dict[str, Any],
        llm: Optional[BaseLLM] = None
    ) -> tuple[bool, float]:
        """
        Default relevance check for interactive skills.

        Uses should_enter_skill_mode() to determine relevance.
        """
        should_enter = await self.should_enter_skill_mode(query, context)
        return should_enter, 0.9 if should_enter else 0.0

    async def execute(
        self,
        query: str,
        context: dict[str, Any],
        llm: BaseLLM,
        tools: dict[str, Any]
    ) -> dict[str, Any]:
        """
        Execute interactive skill (calls initialize_session).

        This is the entry point when skill is triggered in agent mode.
        It initializes the skill mode session.
        """
        result = await self.initialize_session(query, context)

        return {
            "success": True,
            "data": result,
            "render_mode": "skill_result",
            "render_type": self.render_type
        }
