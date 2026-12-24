@echo off
title VEYRA AI Assistant
cd /d "%~dp0"

echo Starting VEYRA AI...
python -m veyra
if %errorlevel% neq 0 (
    echo.
    echo Failed to start with `python -m veyra`. Check that Python and dependencies are installed.
)
pause
