@echo off
cd /d %~dp0
echo Installing dependencies (first run only)...
py -m pip install -r requirements.txt
echo.
echo Starting Hindawi Ask: backend + Streamlit UI...
echo Keep this window open. Press Ctrl+C to stop.
py run_all.py
pause
