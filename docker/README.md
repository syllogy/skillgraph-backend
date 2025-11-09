# Docker Configuration

This directory contains Docker-related files for skillgraph.

## Database Schema Management

skillgraph uses SQLAlchemy models for schema management. The database schema is created and managed through:

- **Schema Definition**: [skillgraph/database/models.py](../skillgraph/database/models.py)
- **Schema Reset**: [reset_db.py](../reset_db.py) - Drop and recreate all tables

To initialize or reset the database:

```bash
python reset_db.py
```

This will:
1. Drop all existing tables with CASCADE
2. Create pgvector and pg_trgm extensions
3. Create all tables from SQLAlchemy models
4. Verify the schema

## Database Access

Connect to PostgreSQL:
```bash
docker exec -it skillgraph-postgres psql -U skillgraph
```

Run SQL file:
```bash
docker exec -i skillgraph-postgres psql -U skillgraph skillgraph < your_script.sql
```

## Redis Access

Connect to Redis:
```bash
docker exec -it skillgraph-redis redis-cli
```

## Volumes

Data is persisted in Docker volumes:
- `skillgraph_postgres_data`: PostgreSQL data
- `skillgraph_redis_data`: Redis data

To backup volumes:
```bash
# PostgreSQL
docker exec skillgraph-postgres pg_dump -U skillgraph skillgraph > backup.sql

# Redis
docker exec skillgraph-redis redis-cli --rdb /data/dump.rdb
docker cp skillgraph-redis:/data/dump.rdb ./redis_backup.rdb
```
