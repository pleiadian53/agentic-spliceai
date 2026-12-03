#!/bin/bash
# Start the Research Agent FastAPI server

# Change to the server directory
cd "$(dirname "$0")"

# Start the server
echo "Starting Research Agent API on http://localhost:${NEXUS_PORT:-8006}"
echo "To stop: ./stop_server.sh or press Ctrl+C"
echo ""

mamba run -n agentic-ai python -m uvicorn research_service:app \
    --host "${NEXUS_HOST:-127.0.0.1}" \
    --port "${NEXUS_PORT:-8006}" \
    --reload \
    --log-level info
