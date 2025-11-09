"""
Run skillgraph FastAPI Server

Usage:
    python run_api.py

Or with uvicorn directly:
    uvicorn skillgraph.api.app:app --reload --host 0.0.0.0 --port 8000

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""
import uvicorn
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

if __name__ == "__main__":
    # Set development environment
    os.environ["ENVIRONMENT"] = "development"

    # Run server
    uvicorn.run(
        "skillgraph.api.app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,  # Auto-reload on code changes
        log_level="info"
    )
