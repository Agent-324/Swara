@echo off
cd /d "%~dp0"
echo Swara - notebook host and one phone guest. Keep this window open.
".venv\Scripts\python.exe" -X utf8 -u demo\foreground.py
if errorlevel 1 pause
