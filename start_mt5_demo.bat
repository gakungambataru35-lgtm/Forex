@echo off
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
cd /d "%~dp0"

set "PY_EXE=C:\Users\Mark\AppData\Local\Programs\Python\Python311\python.exe"
if not exist "%PY_EXE%" set "PY_EXE=python"

echo ============================================================================
echo   Starting Forex Bot - MetaTrader 5 Demo Loop
echo   Make sure MetaTrader 5 is open and "Algo Trading" is ON (green).
echo   Press Ctrl+C to stop cleanly.
echo ============================================================================
echo.

"%PY_EXE%" -u 09_live_paper_trader.py --mt5 --loop

echo.
echo Bot exited with code %ERRORLEVEL%.
pause
