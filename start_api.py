#!/usr/bin/env python3
"""
Startup script for RAG API server.

This script starts the FastAPI server with proper configuration
and provides helpful information about the service.
"""

import argparse
import os
import sys
from pathlib import Path


def main():
    """Main startup function."""
    parser = argparse.ArgumentParser(description="Start RAG API server")
    parser.add_argument(
        "--host", 
        default="0.0.0.0", 
        help="Host to bind to (default: 0.0.0.0)"
    )
    parser.add_argument(
        "--port", 
        type=int, 
        default=8000, 
        help="Port to bind to (default: 8000)"
    )
    parser.add_argument(
        "--reload", 
        action="store_true", 
        help="Enable auto-reload for development"
    )
    parser.add_argument(
        "--log-level", 
        default="info", 
        choices=["debug", "info", "warning", "error"],
        help="Log level (default: info)"
    )
    
    args = parser.parse_args()
    
    # Check if we're in the right directory
    if not Path("src/rag/api.py").exists():
        print("❌ Error: Please run from the project root directory")
        print("   Expected location: /path/to/rag/")
        print("   Current directory:", os.getcwd())
        sys.exit(1)
    
    # Check environment variables
    print("🔧 Environment Check:")
    print("-" * 30)
    
    env_vars = {
        "GOOGLE_API_KEY": "Google Gemini (recommended)",
        "OPENAI_API_KEY": "OpenAI GPT models", 
    }
    
    for var, description in env_vars.items():
        if os.getenv(var):
            print(f"   ✅ {var} - {description}")
        else:
            print(f"   ⚠️  {var} - {description} (not set)")
    
    print("   ℹ️  Ollama - Local models (no API key needed)")
    
    print()
    print("🚀 Starting RAG API Server...")
    print(f"   Host: {args.host}")
    print(f"   Port: {args.port}")
    print(f"   Reload: {args.reload}")
    print(f"   Log Level: {args.log_level}")
    print()
    print("📖 Once started, visit:")
    print(f"   • API Docs: http://localhost:{args.port}/docs")
    print(f"   • Health Check: http://localhost:{args.port}/health")
    print()
    print("🛑 Press Ctrl+C to stop the server")
    print("=" * 50)
    
    # Import and start uvicorn
    try:
        import uvicorn
        
        uvicorn.run(
            "src.rag.api:app",
            host=args.host,
            port=args.port,
            reload=args.reload,
            log_level=args.log_level,
            access_log=True
        )
        
    except ImportError:
        print("❌ Error: uvicorn not installed")
        print("   Install with: pip install uvicorn")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n👋 Server stopped by user")
    except Exception as e:
        print(f"❌ Error starting server: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()