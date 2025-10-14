#!/usr/bin/env python3
"""
Startup script for Autogen DS Toolkit Web UI
"""
import subprocess
import sys
from pathlib import Path


def main():
    """Start the web application."""
    print("=" * 60)
    print("🚀 Starting Autogen DS Toolkit Web UI")
    print("=" * 60)
    
    # Check if required directories exist
    static_dir = Path("static")
    if not static_dir.exists():
        print("❌ Error: static directory not found!")
        print("Please ensure static/index.html exists.")
        sys.exit(1)
    
    # Create uploads directory if it doesn't exist
    uploads_dir = Path("uploads")
    uploads_dir.mkdir(exist_ok=True)
    
    print("\n✅ Environment check passed")
    print("\n📦 Starting server...")
    print("   URL: http://localhost:8000")
    print("   Press Ctrl+C to stop the server\n")
    print("=" * 60 + "\n")
    
    try:
        # Run the FastAPI application
        subprocess.run([
            sys.executable, "-m", "uvicorn",
            "app:app",
            "--host", "0.0.0.0",
            "--port", "8000",
            "--reload"
        ])
    except KeyboardInterrupt:
        print("\n\n" + "=" * 60)
        print("👋 Server stopped successfully")
        print("=" * 60)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()


