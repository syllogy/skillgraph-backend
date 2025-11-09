"""
Quick test script to run the skillgraph Agent.

Usage:
    python test_agent.py

Make sure:
1. Docker containers are running (PostgreSQL, Redis)
2. .env file has API keys configured
3. Database migrations are applied
"""
import asyncio
import os
from uuid import uuid4
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

from skillgraph.agent import Agent


async def test_agent():
    """Test the skillgraph agent with a simple query."""

    print("🚀 Starting skillgraph Agent Test...")
    print("=" * 60)

    # Create agent
    print("\n📦 Creating agent...")
    agent = Agent(config_path="agent.config.yml")

    try:
        # Initialize agent
        print("🔧 Initializing agent (loading models, skills, warming caches)...")
        await agent.initialize()
        print("✅ Agent initialized successfully!")

        # Test 1: Simple chat
        print("\n" + "=" * 60)
        print("TEST 1: Simple Chat")
        print("=" * 60)

        user_id = str(uuid4())  # Generate a proper UUID
        message = "Hello! What can you help me with?"

        print(f"\n💬 User: {message}")
        print("🤖 Agent: ", end="", flush=True)

        response = await agent.chat(
            user_id=user_id,
            message=message,
        )

        print(response["response"])
        print(f"\n📊 Metadata:")
        print(f"  - Conversation ID: {response['conversation_id']}")
        print(f"  - Message ID: {response['message_id']}")

        # Test 2: Streaming response
        print("\n" + "=" * 60)
        print("TEST 2: Streaming Chat")
        print("=" * 60)

        message2 = "Can you tell me about skillgraph?"
        conversation_id = response["conversation_id"]

        print(f"\n💬 User: {message2}")
        print("🤖 Agent: ", end="", flush=True)

        async for chunk in agent.stream(
            user_id=user_id,
            message=message2,
            conversation_id=conversation_id,
        ):
            print(chunk, end="", flush=True)

        print("\n")

        # Test 3: Complexity classification
        print("\n" + "=" * 60)
        print("TEST 3: Complexity Classification")
        print("=" * 60)

        test_queries = [
            "What's 2 + 2?",
            "Compare our Q3 vs Q4 revenue trends",
            "Develop a comprehensive market entry strategy for Southeast Asia",
        ]

        for query in test_queries:
            complexity = await agent.classify_complexity(query)
            print(f"\n📝 Query: {query}")
            print(f"🎯 Complexity: {complexity}")

        print("\n" + "=" * 60)
        print("✅ All tests passed!")
        print("=" * 60)

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

    finally:
        # Cleanup
        print("\n🧹 Shutting down agent...")
        await agent.shutdown()
        print("✅ Agent shutdown complete!")


async def test_minimal():
    """Minimal test - just check if agent can initialize."""
    print("🧪 Minimal Test: Can agent initialize?")

    agent = Agent(config_path="agent.config.yml")

    try:
        await agent.initialize()
        print("✅ SUCCESS! Agent initialized.")
        return True
    except Exception as e:
        print(f"❌ FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        await agent.shutdown()


if __name__ == "__main__":
    import sys

    # Check if minimal test requested
    if len(sys.argv) > 1 and sys.argv[1] == "--minimal":
        asyncio.run(test_minimal())
    else:
        asyncio.run(test_agent())
