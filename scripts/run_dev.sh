#!/bin/bash

# DISABLE_NEST_ASYNCIO=True

# Navigate to the project root (if not already there)
cd "$(dirname "$0")/.."

# Activate the Poetry environment and install dependencies
poetry install

# Run the FastAPI application with hot reload enabled
poetry run fastapi dev src/main.py --port 8001