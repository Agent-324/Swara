@echo off
cd /d "%~dp0"
echo Open http://127.0.0.1:8765/ in two browser windows. Press Ctrl+C here to stop.
".venv\Scripts\python.exe" server.py %*
if errorlevel 1 pause
