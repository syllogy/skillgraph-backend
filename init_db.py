"""
Initialize database schema for skillgraph.

This script creates all tables defined in skillgraph.database.models.

Usage:
    python init_db.py
"""
import asyncio
import sys
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy import text
from skillgraph.database.models import Base
from skillgraph.database.connection import db_manager


async def init_database():
    """Create all tables in the database."""
    print("Initializing database schema...")
    
    try:
        # Use the db_manager's database URL
        engine = create_async_engine(db_manager.database_url, echo=True)
        
        async with engine.begin() as conn:
            print("Enabling pgvector extension...")
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            print("✓ pgvector extension enabled")
            
            print("Creating tables...")
            await conn.run_sync(Base.metadata.create_all)
            print("✓ All tables created successfully!")
        
        await engine.dispose()
        print("\n✓ Database initialization complete!")
        
    except Exception as e:
        print(f"\n✗ Error initializing database: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(init_database())
