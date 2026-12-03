#!/usr/bin/env python3
"""
Nexus Research Agent Web Server

Entry point for the research agent web interface.
Provides a FastAPI-based web UI for submitting research requests,
monitoring progress, and downloading reports.

Usage:
    nexus-research-server

    Or directly:
    python -m nexus.agents.research.server.app

Configuration:
    - Host: 127.0.0.1 (local machine only); set NEXUS_HOST to change it
    - Port: 8006; set NEXUS_PORT to change it
    - Log level: info

Environment Variables:
    - OPENAI_API_KEY: Required for OpenAI models
    - TAVILY_API_KEY: Required for web search
    - ANTHROPIC_API_KEY: Optional for Claude models
    - GOOGLE_API_KEY: Optional for Gemini models
"""

import sys
import uvicorn

from nexus.agents.research.server import config
from nexus.agents.research.server.research_service import app


def main():
    """
    Start the Nexus Research Agent web server.
    
    The server is accessible at http://localhost:8006, and from the network
    only if NEXUS_HOST is set.
    
    Press Ctrl+C to stop the server.
    """
    print("=" * 60)
    print("🚀 Starting Nexus Research Agent Web Server")
    print("=" * 60)
    print()
    print("📍 Server will be available at:")
    print(f"   - Local:   http://localhost:{config.PORT}")
    print()
    print("📚 API Documentation:")
    print(f"   - Swagger UI: http://localhost:{config.PORT}/docs")
    print(f"   - ReDoc:      http://localhost:{config.PORT}/redoc")
    print()
    print("⚙️  Configuration:")
    print(f"   - Host: {config.HOST}")
    print(f"   - Port: {config.PORT}")
    print("   - Log level: info")
    print()
    print("🛑 Press Ctrl+C to stop the server")
    print("=" * 60)
    print()
    
    try:
        uvicorn.run(
            app,
            host=config.HOST,
            port=config.PORT,
            log_level="info",
            access_log=True,
        )
    except KeyboardInterrupt:
        print("\n")
        print("=" * 60)
        print("🛑 Server stopped by user")
        print("=" * 60)
        sys.exit(0)
    except Exception as e:
        print("\n")
        print("=" * 60)
        print(f"❌ Server error: {e}")
        print("=" * 60)
        sys.exit(1)


if __name__ == "__main__":
    main()
