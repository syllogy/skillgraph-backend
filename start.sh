#!/bin/bash
# Render.com startup script for skillgraph API

# Run database migrations if needed (uncomment when you have migrations)
# alembic upgrade head

# Start the FastAPI application
uvicorn skillgraph.api.app:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1
