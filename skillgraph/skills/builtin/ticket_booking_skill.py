"""
Ticket Booking Skill - Example interactive skill for booking event tickets

This is a reference implementation showing how to build multi-turn workflows
using the InteractiveSkill base class.

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""

from typing import Any
import logging

from ..interactive_skill import InteractiveSkill

logger = logging.getLogger(__name__)


class TicketBookingSkill(InteractiveSkill):
    """
    Interactive ticket booking workflow.

    Workflow steps:
    1. confirm_event: Show event details and ask for confirmation
    2. select_quantity: Ask how many tickets
    3. payment: Choose payment method
    4. complete: Finalize booking

    This demonstrates:
    - Multi-step state management
    - Conditional workflow based on user responses
    - Rich UI components (event cards, payment options)
    - Graceful cancellation handling
    - Strategy upgrade (forces detailed mode)
    """

    def __init__(self):
        super().__init__(
            name="ticket_booking",
            description="Book tickets for events, concerts, and shows",
            max_turns=10,
            strategy_requirement="detailed",  # Force detailed mode for booking
            render_type="booking_workflow",
            use_cases=[
                "Book tickets for concerts",
                "Purchase event tickets",
                "Buy show tickets",
                "Reserve seats for events"
            ],
            example_queries=[
                "Book 2 tickets for the concert",
                "I want to buy tickets for the show",
                "Reserve seats for tomorrow's event"
            ],
            keywords=["book", "buy", "purchase", "reserve", "ticket", "tickets", "event", "concert", "show"]
        )

    async def should_enter_skill_mode(
        self,
        query: str,
        context: dict[str, Any]
    ) -> bool:
        """
        Enter skill mode when user wants to book tickets.

        Looks for booking intent keywords like "book", "buy", "purchase", "reserve"
        combined with "ticket", "tickets", "event", etc.
        """
        query_lower = query.lower()

        # Booking action keywords
        booking_actions = ["book", "buy", "purchase", "reserve", "get"]
        has_action = any(action in query_lower for action in booking_actions)

        # Ticket/event keywords
        ticket_keywords = ["ticket", "tickets", "event", "concert", "show", "seats", "seat"]
        has_tickets = any(keyword in query_lower for keyword in ticket_keywords)

        should_enter = has_action and has_tickets

        if should_enter:
            logger.info(f"[TICKET_BOOKING] Skill mode triggered: action={has_action}, tickets={has_tickets}")

        return should_enter

    async def initialize_session(
        self,
        query: str,
        context: dict[str, Any]
    ) -> dict[str, Any]:
        """
        Start booking workflow by searching for event in query.

        In a real implementation, this would:
        1. Extract event name from query using LLM
        2. Search event database/API
        3. Show event details to user

        For this demo, we'll create a mock event.
        """
        logger.info(f"[TICKET_BOOKING] Initializing session")
        logger.info(f"[TICKET_BOOKING]   Query: {query}")

        # Mock event search (in production, use web_search or event API)
        event = await self._search_event(query)

        if not event:
            # No event found - exit immediately
            return {
                "done": True,
                "prompt": "Sorry, I couldn't find that event. Could you provide more details or try a different event name?",
                "state": {},
                "summary": "Event not found"
            }

        # Event found - start workflow
        return {
            "done": False,
            "mode": "skill_mode",
            "prompt": f"Great! I found: **{event['name']}** on {event['date']} at {event['venue']}.\n\nPrice: ${event['price']} per ticket\n\nWould you like to proceed with booking?",
            "render": {
                "type": "event_confirmation",
                "event": event,
                "buttons": ["Yes, book it!", "No, cancel", "Show more details"]
            },
            "state": {
                "step": "confirm_event",
                "event": event
            },
            "force_detailed": True
        }

    async def handle_turn(
        self,
        user_input: str,
        state: dict[str, Any],
        context: dict[str, Any]
    ) -> dict[str, Any]:
        """
        Handle each workflow step based on current state.
        """
        step = state.get("step", "unknown")
        logger.info(f"[TICKET_BOOKING] Handling turn: step={step}, input={user_input}")

        if step == "confirm_event":
            return await self._handle_event_confirmation(user_input, state)
        elif step == "select_quantity":
            return await self._handle_quantity_selection(user_input, state)
        elif step == "payment":
            return await self._handle_payment_selection(user_input, state)
        else:
            # Unknown step - error recovery
            return {
                "done": True,
                "prompt": "Something went wrong. Let's start over if you'd like to book tickets!",
                "state": state,
                "summary": "Error: unknown workflow step",
                "error": f"Unknown step: {step}"
            }

    async def _search_event(self, query: str) -> dict[str, Any]:
        """
        Mock event search.

        In production, this would:
        1. Use utility LLM to extract event name from query
        2. Call event search API or web_search skill
        3. Return structured event data

        For demo, we return a mock event.
        """
        # Extract event name (mock - in production use LLM)
        event_name = "Summer Music Festival"  # Would extract from query

        # Mock event data
        return {
            "id": "evt_123",
            "name": "Summer Music Festival 2025",
            "date": "July 15, 2025",
            "time": "7:00 PM",
            "venue": "Madison Square Garden",
            "price": 75,
            "available_seats": 150,
            "description": "The biggest summer music festival featuring top artists from around the world!",
            "image_url": "https://example.com/event-image.jpg"
        }

    async def _handle_event_confirmation(
        self,
        user_input: str,
        state: dict[str, Any]
    ) -> dict[str, Any]:
        """
        Handle event confirmation step.

        User can:
        - Confirm: Move to quantity selection
        - Cancel: Exit workflow
        - More details: Show additional info (stay in same step)
        """
        user_input_lower = user_input.lower()

        # Check for cancellation
        if any(word in user_input_lower for word in ["no", "cancel", "nevermind", "exit", "quit"]):
            return {
                "done": True,
                "prompt": "No problem! Booking cancelled. Let me know if there's anything else I can help with!",
                "state": state,
                "summary": "User cancelled booking at event confirmation"
            }

        # Check for more details request
        if any(word in user_input_lower for word in ["details", "more", "info", "information"]):
            event = state["event"]
            return {
                "done": False,
                "prompt": f"**{event['name']}**\n\n{event['description']}\n\n📅 Date: {event['date']}\n🕐 Time: {event['time']}\n📍 Venue: {event['venue']}\n💺 Available seats: {event['available_seats']}\n💵 Price: ${event['price']} per ticket\n\nWould you like to book tickets?",
                "render": {
                    "type": "event_details",
                    "event": event,
                    "buttons": ["Yes, book it!", "No, cancel"]
                },
                "state": state  # Stay in same step
            }

        # Confirmation (yes, sure, ok, book it, etc.)
        return {
            "done": False,
            "prompt": "Perfect! How many tickets would you like?",
            "render": {
                "type": "number_input",
                "label": "Number of tickets",
                "min": 1,
                "max": min(10, state["event"]["available_seats"]),
                "default": 2
            },
            "state": {
                **state,
                "step": "select_quantity"
            }
        }

    async def _handle_quantity_selection(
        self,
        user_input: str,
        state: dict[str, Any]
    ) -> dict[str, Any]:
        """
        Handle quantity selection step.

        Extract number from user input and calculate total.
        """
        # Extract quantity from input
        try:
            # Try to parse as number
            quantity = int(user_input.strip())

            if quantity < 1:
                return {
                    "done": False,
                    "prompt": "Please enter a number of tickets (at least 1).",
                    "state": state  # Stay in same step
                }

            max_available = state["event"]["available_seats"]
            if quantity > max_available:
                return {
                    "done": False,
                    "prompt": f"Sorry, only {max_available} tickets are available. How many would you like?",
                    "state": state  # Stay in same step
                }

        except ValueError:
            # Not a valid number
            return {
                "done": False,
                "prompt": "I didn't catch that. Please enter the number of tickets you'd like (e.g., 2, 3, 4).",
                "state": state  # Stay in same step
            }

        # Calculate total
        price_per_ticket = state["event"]["price"]
        total = quantity * price_per_ticket

        # Move to payment
        return {
            "done": False,
            "prompt": f"Great! {quantity} ticket(s) × ${price_per_ticket} = **${total}**\n\nHow would you like to pay?",
            "render": {
                "type": "payment_options",
                "amount": total,
                "options": [
                    {"id": "card", "label": "Credit/Debit Card", "icon": "💳"},
                    {"id": "upi", "label": "UPI", "icon": "📱"},
                    {"id": "wallet", "label": "Digital Wallet", "icon": "👛"}
                ]
            },
            "state": {
                **state,
                "step": "payment",
                "quantity": quantity,
                "total": total
            }
        }

    async def _handle_payment_selection(
        self,
        user_input: str,
        state: dict[str, Any]
    ) -> dict[str, Any]:
        """
        Handle payment method selection.

        In production, this would:
        1. Initiate payment flow
        2. Return payment link/UI
        3. Wait for payment confirmation
        4. Update booking status

        For demo, we simulate success.
        """
        payment_method = user_input.strip().lower()

        # Extract payment method
        if "card" in payment_method or "credit" in payment_method or "debit" in payment_method:
            method_name = "Credit/Debit Card"
        elif "upi" in payment_method:
            method_name = "UPI"
        elif "wallet" in payment_method or "digital" in payment_method:
            method_name = "Digital Wallet"
        else:
            # Default to first option
            method_name = "Credit/Debit Card"

        # Simulate successful booking
        event = state["event"]
        quantity = state["quantity"]
        total = state["total"]

        # Generate mock booking ID
        event_id = event["id"]
        booking_hash = hash(f'{event_id}{quantity}') % 100000
        booking_id = f"BKG{booking_hash:05d}"

        # Complete workflow
        return {
            "done": True,
            "prompt": f"🎉 **Booking Confirmed!**\n\nBooking ID: `{booking_id}`\n\n✅ Event: {event['name']}\n📅 Date: {event['date']}\n🎟️ Tickets: {quantity}\n💰 Total: ${total}\n💳 Payment: {method_name}\n\nYour tickets have been emailed to you. See you at the event!",
            "render": {
                "type": "booking_confirmation",
                "booking_id": booking_id,
                "event": event,
                "quantity": quantity,
                "total": total,
                "payment_method": method_name
            },
            "state": {
                **state,
                "step": "complete",
                "booking_id": booking_id,
                "payment_method": method_name
            },
            "summary": f"Successfully booked {quantity} tickets for {event['name']} (Total: ${total}, Booking ID: {booking_id})"
        }

    async def validate_exit(
        self,
        state: dict[str, Any]
    ) -> tuple[bool, str]:
        """
        Validate if workflow can safely exit.

        Only allow exit if:
        - Booking is complete (step=complete)
        - User cancelled
        - Error occurred
        """
        step = state.get("step", "unknown")

        if step == "complete":
            return True, "Booking completed successfully"

        if step in ["cancelled", "error"]:
            return True, f"Workflow ended: {step}"

        # Mid-workflow exit
        return False, f"Cannot exit mid-workflow (step={step})"
