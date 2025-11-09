"""
Quick script to view PostgreSQL tables

Usage:
    python view_tables.py                  # List all tables
    python view_tables.py conversations    # View conversations table
    python view_tables.py messages         # View messages table

Copyright 2025 Tejas Parthasarathi Sudarshan
"""
import asyncio
import sys
import os
from dotenv import load_dotenv
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker
from sqlalchemy import text, inspect
from tabulate import tabulate

load_dotenv()


async def list_tables():
    """List all tables in the database."""
    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        print("❌ DATABASE_URL not found in .env file")
        return

    # Create engine
    engine = create_async_engine(database_url, echo=False)

    async with engine.begin() as conn:
        # Get all table names
        result = await conn.execute(text("""
            SELECT table_name
            FROM information_schema.tables
            WHERE table_schema = 'public'
            ORDER BY table_name;
        """))

        tables = result.fetchall()

        print("\n📊 Database Tables:")
        print("=" * 60)
        for table in tables:
            print(f"  • {table[0]}")
        print("=" * 60)
        print(f"\nTotal: {len(tables)} tables\n")

    await engine.dispose()


async def view_table(table_name: str, limit: int = 20):
    """View contents of a specific table."""
    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        print("❌ DATABASE_URL not found in .env file")
        return

    # Create engine
    engine = create_async_engine(database_url, echo=False)

    async with engine.begin() as conn:
        # Get column names
        columns_result = await conn.execute(text(f"""
            SELECT column_name, data_type
            FROM information_schema.columns
            WHERE table_name = '{table_name}'
            ORDER BY ordinal_position;
        """))

        columns = columns_result.fetchall()

        if not columns:
            print(f"❌ Table '{table_name}' not found")
            await engine.dispose()
            return

        # Get row count
        count_result = await conn.execute(text(f"SELECT COUNT(*) FROM {table_name}"))
        total_rows = count_result.scalar()

        # Get data
        data_result = await conn.execute(text(f"SELECT * FROM {table_name} LIMIT {limit}"))
        rows = data_result.fetchall()

        # Format output
        print(f"\n📊 Table: {table_name}")
        print("=" * 100)
        print(f"Total rows: {total_rows} (showing first {min(limit, total_rows)})\n")

        # Column info
        print("Columns:")
        for col_name, col_type in columns:
            print(f"  • {col_name} ({col_type})")
        print()

        # Data
        if rows:
            headers = [col[0] for col in columns]
            print(tabulate(rows, headers=headers, tablefmt="grid", maxcolwidths=30))
        else:
            print("(No rows)")

        print()

    await engine.dispose()


async def describe_table(table_name: str):
    """Show detailed schema information for a table."""
    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        print("❌ DATABASE_URL not found in .env file")
        return

    engine = create_async_engine(database_url, echo=False)

    async with engine.begin() as conn:
        # Get detailed column info
        result = await conn.execute(text(f"""
            SELECT
                column_name,
                data_type,
                character_maximum_length,
                is_nullable,
                column_default
            FROM information_schema.columns
            WHERE table_name = '{table_name}'
            ORDER BY ordinal_position;
        """))

        columns = result.fetchall()

        if not columns:
            print(f"❌ Table '{table_name}' not found")
            await engine.dispose()
            return

        print(f"\n📋 Schema: {table_name}")
        print("=" * 100)

        headers = ["Column", "Type", "Max Length", "Nullable", "Default"]
        print(tabulate(columns, headers=headers, tablefmt="grid"))
        print()

        # Get indexes
        indexes_result = await conn.execute(text(f"""
            SELECT indexname, indexdef
            FROM pg_indexes
            WHERE tablename = '{table_name}';
        """))

        indexes = indexes_result.fetchall()

        if indexes:
            print("Indexes:")
            for idx_name, idx_def in indexes:
                print(f"  • {idx_name}")
                print(f"    {idx_def}")
            print()

    await engine.dispose()


async def main():
    """Main entry point."""
    if len(sys.argv) < 2:
        # No arguments - list all tables
        await list_tables()
        print("\nUsage:")
        print("  python view_tables.py                    # List all tables")
        print("  python view_tables.py TABLE_NAME         # View table data")
        print("  python view_tables.py TABLE_NAME --desc  # Describe table schema")
        print("\nExample:")
        print("  python view_tables.py conversations")
        print("  python view_tables.py messages")
        print("  python view_tables.py skills --desc")
        return

    table_name = sys.argv[1]

    if len(sys.argv) > 2 and sys.argv[2] == "--desc":
        # Describe schema
        await describe_table(table_name)
    else:
        # View data
        await view_table(table_name)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n\n👋 Interrupted")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
