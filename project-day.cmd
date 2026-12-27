@echo off
cd /d "%~dp0"
echo Swara - two-person test. Keep this window open. Ctrl+C ends the session.
echo The HTTPS link uses Cloudflare. Only share it with the friend testing with you.
".venv\Scripts\python.exe" -X utf8 -u demo\host.py %*
if errorlevel 1 pause
