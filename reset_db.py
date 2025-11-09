"""
Database Reset Script

Drops all tables and recreates them with the current schema.
Handles CASCADE properly to avoid foreign key constraint errors.

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""
import asyncio
import sys
from sqlalchemy import text

from skillgraph.database.connection import db_manager
from skillgraph.database.models import Base


async def reset_database(skip_confirmation=False):
    """Drop all tables and recreate them."""
    print("⚠️  WARNING: This will DELETE ALL DATA!")

    if not skip_confirmation:
        response = input("Are you sure you want to continue? (yes/no): ")
        if response.lower() != "yes":
            print("❌ Aborted")
            return

    try:
        print("\n📦 Step 1: Connecting to database...")
        await db_manager.connect()
        engine = db_manager._engine
        print("✓ Connected")
        print()

        print("📦 Step 2: Dropping all existing tables...")
        async with engine.begin() as conn:
            from sqlalchemy import text

            # Drop all tables with CASCADE to handle foreign key constraints
            result = await conn.execute(text("""
                SELECT tablename
                FROM pg_tables
                WHERE schemaname = 'public'
            """))
            tables = [row[0] for row in result]

            if tables:
                print(f"  Dropping {len(tables)} tables with CASCADE...")
                for table in tables:
                    await conn.execute(text(f'DROP TABLE IF EXISTS "{table}" CASCADE'))

            # Also drop any remaining sequences, views, etc.
            await conn.execute(text("DROP SCHEMA IF EXISTS public CASCADE"))
            await conn.execute(text("CREATE SCHEMA public"))
            await conn.execute(text("GRANT ALL ON SCHEMA public TO public"))

        print("✓ All tables dropped")
        print()

        print("📦 Step 3: Creating PostgreSQL extensions...")
        async with engine.begin() as conn:
            # Create required extensions
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS pg_trgm"))

        print("✓ Extensions created")
        print()

        print("📦 Step 4: Creating all tables from SQLAlchemy models...")
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

        print("✓ All tables created")
        print()

        print("📦 Step 5: Verifying schema...")
        async with engine.begin() as conn:
            # Check tables
            result = await conn.execute(text("""
                SELECT tablename
                FROM pg_tables
                WHERE schemaname = 'public'
                ORDER BY tablename
            """))
            tables = [row[0] for row in result]

            print(f"  Found {len(tables)} tables:")
            for table in tables:
                print(f"    • {table}")

            # Check messages table columns
            result = await conn.execute(text("""
                SELECT column_name, data_type
                FROM information_schema.columns
                WHERE table_name = 'messages'
                ORDER BY ordinal_position
            """))
            columns = list(result)

            print(f"\n  Messages table has {len(columns)} columns:")
            important_cols = ['request_message_id', 'response_message_id', 'subject_snapshot', 'object_snapshot', 'embedding']
            for col_name, col_type in columns:
                if col_name in important_cols:
                    print(f"    ✓ {col_name} ({col_type})")

        print("\n✅ Database reset complete!")
        print("\nNew schema is ready with:")
        print("  • Unified messages table (with Subject-Object snapshots)")
        print("  • Message threading (request/response links)")
        print("  • Vector embeddings for semantic search")
        print("  • All other skillgraph tables")

    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
    finally:
        await db_manager.disconnect()


if __name__ == "__main__":
    skip_confirmation = "--yes" in sys.argv or "-y" in sys.argv
    asyncio.run(reset_database(skip_confirmation=skip_confirmation))
