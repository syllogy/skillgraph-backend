# Creating Skills in skillgraph

**Complete guide to building custom skills for skillgraph**

## Table of Contents

1. [What is a Skill?](#what-is-a-skill)
2. [Skill Types](#skill-types)
3. [Creating a Simple Skill](#creating-a-simple-skill)
4. [Creating an Interactive Skill (Skill Mode)](#creating-an-interactive-skill)
5. [Skill Parameters](#skill-parameters)
6. [Using Tools in Skills](#using-tools-in-skills)
7. [Guardrails](#guardrails)
8. [Testing Skills](#testing-skills)
9. [Best Practices](#best-practices)
10. [Examples](#examples)

---

## What is a Skill?

A **skill** is a self-contained capability that combines:
- **Intent Detection**: When to activate (keyword matching, semantic matching)
- **Business Logic**: What to do (orchestrate tools, call APIs, process data)
- **LLM Integration**: How to understand and generate responses

Skills are the "smart" layer that sits above tools (which are "dumb" utilities).

**Example Flow:**
```
User: "What's the weather in Paris?"
  ↓
Intent Analysis → Detects: web_search skill
  ↓
Skill Execution → Uses tools: web_search tool
  ↓
Result → "Currently in Paris it's 22°C and sunny"
```

---

## Skill Types

skillgraph supports two types of skills:

### 1. **One-Shot Skills** (BaseSkill)
Execute once and return results immediately.

**Use cases:**
- Web searches
- Calculations
- Data lookups
- API calls

**Example:**
```python
User: "Search for Python tutorials"
Skill: Executes web_search, returns results
Agent: Synthesizes results into response
```

### 2. **Interactive Skills** (InteractiveSkill - Skill Mode)
Multi-turn workflows where the skill controls the conversation.

**Use cases:**
- Booking tickets (event selection → quantity → payment)
- Form filling (collect info step-by-step)
- Configuration wizards
- Shopping carts

**Example:**
```python
User: "Book 2 tickets for the concert"
Skill: Enters skill mode
  Turn 1: "Found: Summer Festival. Book this?" [Yes/No buttons]
  Turn 2: "How many tickets?" [Number input]
  Turn 3: "Payment method?" [Card/UPI/Wallet]
  Turn 4: "Booking confirmed! ID: BKG12345"
Skill: Exits, returns to agent mode
```

---

## Creating a Simple Skill

### Step 1: Create Skill File

Create a new file in `skillgraph/skills/custom/` (or `skillgraph/skills/builtin/` for built-in skills):

```python
# skillgraph/skills/custom/my_skill.py

from skillgraph.skills.base import BaseSkill
from skillgraph.llm.base import BaseLLM
from typing import Any

class MyCustomSkill(BaseSkill):
    """
    Description of what your skill does.
    """

    def __init__(self):
        super().__init__(
            name="my_custom_skill",
            description="Short description for skill selection",
            render_mode="llm_synthesis",  # or "skill_result" for structured data
            cacheable=False,  # Enable result caching across messages?
            cache_ttl_minutes=15,  # How long to cache results
            use_cases=[
                "Use case 1",
                "Use case 2"
            ],
            example_queries=[
                "Example query 1",
                "Example query 2"
            ],
            keywords=["keyword1", "keyword2", "keyword3"]
        )
```

### Step 2: Implement Required Methods

Every skill must implement two methods:

#### `is_relevant()` - Intent Detection

Determines if this skill can handle the query. Use fast keyword matching or simple heuristics.

```python
async def is_relevant(
    self,
    query: str,
    context: dict[str, Any],
    llm: Optional[BaseLLM] = None
) -> tuple[bool, float]:
    """
    Check if skill is relevant to query.

    Returns:
        (is_relevant, confidence_score)
        - is_relevant: True if skill should handle this
        - confidence_score: 0.0-1.0 (higher = more confident)
    """
    query_lower = query.lower()

    # Keyword matching
    if "weather" in query_lower and "forecast" in query_lower:
        return True, 0.9  # Very confident

    if "weather" in query_lower:
        return True, 0.7  # Moderately confident

    return False, 0.0  # Not relevant
```

**Tips:**
- Keep this method **fast** (no LLM calls if possible)
- Return confidence scores to help router decide between similar skills
- Use context for more intelligent matching:
  ```python
  # Check conversation history
  history = context.get("conversation_history", [])
  if any("weather" in msg.get("content", "") for msg in history[-3:]):
      confidence += 0.1  # Boost if weather was discussed recently
  ```

#### `execute()` - Skill Logic

Execute the skill's main functionality.

```python
async def execute(
    self,
    query: str,
    context: dict[str, Any],
    llm: BaseLLM,
    tools: dict[str, Any]
) -> dict[str, Any]:
    """
    Execute skill logic.

    Args:
        query: User's query
        context: Conversation context (user_id, conversation_id, etc.)
        llm: LLM instance for understanding and generation
        tools: Available tools (web_search, database, api_call, etc.)

    Returns:
        For render_mode="llm_synthesis":
        {
            "success": True,
            "data": "Raw data or results",
            "render_mode": "llm_synthesis"
        }

        For render_mode="skill_result":
        {
            "success": True,
            "data": {
                "structured": "data",
                "for": "frontend rendering"
            },
            "render_mode": "skill_result",
            "render_type": "weather_card"  # Frontend component type
        }
    """
    # 1. Extract intent from query using LLM
    extraction_prompt = f"""Extract the city name from this query:
    "{query}"

    Return only the city name, nothing else."""

    response = await llm.generate(
        messages=[{"role": "user", "content": extraction_prompt}],
        temperature=0.0,
        max_tokens=50
    )

    city = response.content.strip()

    # 2. Use tools to fetch data
    web_search = tools.get("web_search")
    if web_search:
        search_results = await web_search.execute(
            query=f"current weather in {city}",
            max_results=3
        )

    # 3. Return results
    return {
        "success": True,
        "data": {
            "city": city,
            "results": search_results
        },
        "render_mode": "llm_synthesis"
    }
```

### Step 3: Register Skill

Add your skill to the registry:

```python
# In skillgraph/skills/registry.py

async def load_custom_skills(self) -> None:
    """Load custom skills."""
    from .custom.my_skill import MyCustomSkill

    custom_skills = [
        MyCustomSkill(),
        # ... other custom skills
    ]

    for skill in custom_skills:
        self.register(skill)
```

---

## Creating an Interactive Skill

Interactive skills use **Skill Mode** for multi-turn workflows.

### Step 1: Inherit from InteractiveSkill

```python
# skillgraph/skills/custom/booking_skill.py

from skillgraph.skills.interactive_skill import InteractiveSkill
from typing import Any

class BookingSkill(InteractiveSkill):
    """Multi-turn booking workflow."""

    def __init__(self):
        super().__init__(
            name="booking_skill",
            description="Book tickets for events",
            max_turns=10,  # Max conversation turns in skill mode
            strategy_requirement="detailed",  # Force detailed conversation strategy
            render_type="booking_workflow",  # Frontend component name
            use_cases=[
                "Book event tickets",
                "Purchase concert tickets"
            ],
            keywords=["book", "buy", "purchase", "tickets"]
        )
```

### Step 2: Implement should_enter_skill_mode()

Decide when to take control of the conversation:

```python
async def should_enter_skill_mode(
    self,
    query: str,
    context: dict[str, Any]
) -> bool:
    """
    Return True to enter skill mode.
    """
    query_lower = query.lower()

    # Check for booking intent
    has_action = any(word in query_lower for word in ["book", "buy", "purchase"])
    has_tickets = any(word in query_lower for word in ["ticket", "tickets", "event"])

    return has_action and has_tickets
```

### Step 3: Implement initialize_session()

Start the skill mode workflow:

```python
async def initialize_session(
    self,
    query: str,
    context: dict[str, Any]
) -> dict[str, Any]:
    """
    Initialize skill mode session.

    Returns workflow state and first prompt/UI.
    """
    # Extract event name from query
    event = await self._find_event(query)

    if not event:
        # No event found - exit immediately
        return {
            "done": True,
            "prompt": "Sorry, couldn't find that event.",
            "state": {},
            "summary": "Event not found"
        }

    # Event found - start workflow
    return {
        "done": False,  # Workflow continues
        "mode": "skill_mode",  # Signal skill mode
        "prompt": f"Found: {event['name']}. Book this?",
        "render": {
            "type": "event_confirmation",
            "event": event,
            "buttons": ["Yes", "No", "More details"]
        },
        "state": {
            "step": "confirm_event",  # Current workflow step
            "event": event  # Preserve event data
        },
        "force_detailed": True  # Optional: upgrade to detailed strategy
    }
```

### Step 4: Implement handle_turn()

Handle each user response in the workflow:

```python
async def handle_turn(
    self,
    user_input: str,
    state: dict[str, Any],
    context: dict[str, Any]
) -> dict[str, Any]:
    """
    Handle one turn in skill mode.

    Args:
        user_input: User's response
        state: Current workflow state (from previous turn)
        context: Conversation context

    Returns workflow state and next prompt/UI or completion.
    """
    step = state.get("step", "unknown")

    if step == "confirm_event":
        return await self._handle_confirmation(user_input, state)
    elif step == "select_quantity":
        return await self._handle_quantity(user_input, state)
    elif step == "payment":
        return await self._handle_payment(user_input, state)
    else:
        # Unknown step - error recovery
        return {
            "done": True,
            "prompt": "Something went wrong. Let's start over!",
            "state": state,
            "summary": "Error: unknown step"
        }

async def _handle_confirmation(self, user_input: str, state: dict) -> dict:
    """Handle event confirmation step."""
    if any(word in user_input.lower() for word in ["yes", "sure", "ok", "book"]):
        # User confirmed - move to quantity selection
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
                "step": "select_quantity"  # Update workflow step
            }
        }
    else:
        # User cancelled
        return {
            "done": True,  # Exit skill mode
            "prompt": "Booking cancelled. Anything else I can help with?",
            "state": state,
            "summary": "User cancelled booking"  # Summary for agent
        }
```

### Step 5: Implement validate_exit() (Optional)

Ensure safe exit from skill mode:

```python
async def validate_exit(
    self,
    state: dict[str, Any]
) -> tuple[bool, str]:
    """
    Validate if skill can safely exit.

    Returns:
        (can_exit, reason)
    """
    step = state.get("step", "unknown")

    if step == "payment_processing":
        # Don't exit during payment
        return False, "Cannot exit during payment processing"

    return True, "Safe to exit"
```

---

## Skill Parameters

### render_mode

Controls how results are presented:

| Mode | Description | Use Case | Example |
|------|-------------|----------|---------|
| `"llm_synthesis"` | LLM processes and synthesizes results | Calculations, summaries, explanations | Calculator skill |
| `"skill_result"` | Structured data for frontend rendering | Search results, cards, lists | Web search, events |

### cacheable

Enable result caching across messages:

```python
BaseSkill(
    name="news_search",
    cacheable=True,  # Cache results
    cache_ttl_minutes=30  # Cache for 30 minutes
)
```

**When to use:**
- Results don't change frequently (news, product info)
- Same query might be asked multiple times
- API calls are expensive

**When NOT to use:**
- Real-time data (stock prices, live scores)
- User-specific data
- Sensitive information

### strategy_requirement

Control conversation strategy for your skill:

```python
InteractiveSkill(
    strategy_requirement="detailed"  # Force detailed mode
)
```

Options:
- `"lightweight"`: Can run in lightweight mode (5 messages history)
- `"detailed"`: Requires detailed mode (10 messages + summary)
- `"auto"`: Adapts to current strategy (default)

---

## Using Tools in Skills

Tools are passed to `execute()` method. Available tools:

```python
async def execute(self, query, context, llm, tools):
    # Web search
    web_search = tools.get("web_search")
    results = await web_search.execute(query="...", max_results=5)

    # Database query
    database = tools.get("database")
    data = await database.query("SELECT * FROM ...")

    # API call
    api_call = tools.get("api_call")
    response = await api_call.execute(
        url="https://api.example.com/data",
        method="GET"
    )

    # File operations
    file_ops = tools.get("file_ops")
    content = await file_ops.read("file.txt")
```

See [Creating Tools Guide](./creating-tools.md) for more details.

---

## Guardrails

Guardrails are security checks that run before skill execution:

```python
from skillgraph.guardrails.rate_limit import RateLimitGuardrail
from skillgraph.guardrails.content_filter import ContentFilterGuardrail

class MySkill(BaseSkill):
    def __init__(self):
        super().__init__(...)

        # Add guardrails
        self.add_guardrail(RateLimitGuardrail(max_calls_per_minute=10))
        self.add_guardrail(ContentFilterGuardrail(block_nsfw=True))
```

If any guardrail fails, skill execution is terminated.

---

## Testing Skills

### Unit Tests

```python
# tests/test_my_skill.py

import pytest
from skillgraph.skills.custom.my_skill import MyCustomSkill

@pytest.mark.asyncio
async def test_skill_relevance():
    skill = MyCustomSkill()

    # Test relevant query
    is_relevant, score = await skill.is_relevant(
        query="What's the weather in Paris?",
        context={},
        llm=None
    )

    assert is_relevant == True
    assert score > 0.7

    # Test irrelevant query
    is_relevant, score = await skill.is_relevant(
        query="Calculate 2 + 2",
        context={},
        llm=None
    )

    assert is_relevant == False


@pytest.mark.asyncio
async def test_skill_execution():
    skill = MyCustomSkill()

    # Mock LLM and tools
    mock_llm = MockLLM()
    mock_tools = {"web_search": MockWebSearch()}

    result = await skill.execute(
        query="Weather in Paris",
        context={},
        llm=mock_llm,
        tools=mock_tools
    )

    assert result["success"] == True
    assert "data" in result
```

### Integration Tests

Test complete workflow:

```python
@pytest.mark.asyncio
async def test_booking_workflow():
    skill = BookingSkill()

    # 1. Initialize session
    result = await skill.initialize_session(
        query="Book tickets for concert",
        context={}
    )

    assert result["done"] == False
    assert result["state"]["step"] == "confirm_event"

    # 2. Confirm event
    result = await skill.handle_turn(
        user_input="Yes, book it",
        state=result["state"],
        context={}
    )

    assert result["state"]["step"] == "select_quantity"

    # 3. Select quantity
    result = await skill.handle_turn(
        user_input="2",
        state=result["state"],
        context={}
    )

    assert result["state"]["step"] == "payment"
    assert result["state"]["quantity"] == 2
```

---

## Best Practices

### 1. **Clear Intent Detection**

```python
# ❌ Too broad
if "search" in query:
    return True, 0.8

# ✅ Specific
if "search" in query and ("web" in query or "google" in query):
    return True, 0.9
```

### 2. **Error Handling**

```python
async def execute(self, query, context, llm, tools):
    try:
        web_search = tools.get("web_search")
        if not web_search:
            return {
                "success": False,
                "error": "Web search tool not available"
            }

        results = await web_search.execute(query)
        return {"success": True, "data": results}

    except Exception as e:
        logger.error(f"Skill execution failed: {e}")
        return {
            "success": False,
            "error": str(e)
        }
```

### 3. **Stateless Design** (for one-shot skills)

Don't rely on instance variables - use context instead:

```python
# ❌ Stateful
self.last_query = query  # Bad

# ✅ Stateless
context["last_query"] = query  # Good
```

### 4. **Skill Mode State Management** (for interactive skills)

Always preserve state across turns:

```python
return {
    "done": False,
    "prompt": "...",
    "state": {
        **state,  # Preserve existing state
        "step": "new_step",  # Update step
        "new_data": "value"  # Add new data
    }
}
```

### 5. **Graceful Degradation**

```python
if not event:
    # Don't crash - return helpful message
    return {
        "done": True,
        "prompt": "Couldn't find that event. Try a different name?",
        "summary": "Event not found"
    }
```

---

## Examples

See these built-in skills for reference:

1. **WebSearchSkill** (`skills/builtin/web_search_skill.py`)
   - One-shot skill
   - Uses web_search tool
   - Returns structured data (skill_result mode)

2. **CalculatorSkill** (`skills/builtin/calculator_skill.py`)
   - One-shot skill
   - Uses calculator tool
   - LLM synthesis mode

3. **TicketBookingSkill** (`skills/builtin/ticket_booking_skill.py`)
   - Interactive skill (skill mode)
   - Multi-turn workflow
   - Rich UI components
   - State management example

---

## Next Steps

- [Creating Tools →](./creating-tools.md)
- [Skill Mode Deep Dive →](./skill-mode.md)
- [Architecture Overview →](./architecture.md)
- [API Reference →](./api-reference.md)
