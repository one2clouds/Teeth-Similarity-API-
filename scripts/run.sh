#!/bin/bash

export DISABLE_NEST_ASYNCIO=True
# Navigate to the project root (if not already there)
cd "$(dirname "$0")/.."

# Activate the Poetry environment and install dependencies
poetry install

# Run the FastAPI application with hot reload enabled
poetry run fastapi run src/main.py
