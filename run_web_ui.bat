@echo off
title VEYRA Web Studio
cd /d "%~dp0"

echo ===================================================
echo     Launching VEYRA Web Studio
echo ===================================================
echo Starting server at http://localhost:7860 ...
echo.

python -m veyra.web_ui --port 7860
if %errorlevel% neq 0 (
    echo.
    echo Failed to start the VEYRA web UI. Check that Python and dependencies are installed.
)
pause
