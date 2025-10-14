@echo off
REM Startup script for Autogen DS Toolkit Web UI (Windows)

echo ============================================================
echo Starting Autogen DS Toolkit Web UI
echo ============================================================
echo.

REM Create uploads directory if it doesn't exist
if not exist "uploads" mkdir uploads

REM Check if static directory exists
if not exist "static\index.html" (
    echo Error: static/index.html not found!
    echo Please ensure the static directory and index.html exist.
    pause
    exit /b 1
)

echo Environment check passed
echo.
echo Starting server...
echo URL: http://localhost:8000
echo Press Ctrl+C to stop the server
echo.
echo ============================================================
echo.

REM Start the FastAPI application
python -m uvicorn app:app --host 0.0.0.0 --port 8000 --reload

pause


