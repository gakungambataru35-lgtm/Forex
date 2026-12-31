@echo off
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
cd /d "%~dp0"

set "PY_EXE=C:\Users\Mark\AppData\Local\Programs\Python\Python311\python.exe"
if not exist "%PY_EXE%" set "PY_EXE=python"

echo ============================================================================
echo   Starting Forex Bot - Yahoo Finance 4H Paper Simulation Loop
echo   Press Ctrl+C to stop cleanly.
echo ============================================================================
echo.

"%PY_EXE%" -u 09_live_paper_trader.py --loop

echo.
echo Bot exited with code %ERRORLEVEL%.
pause
