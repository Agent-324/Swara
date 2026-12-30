@echo off
cd /d "%~dp0"
echo Swara - CPU call. Keep this window open. Ctrl+C stops the room.
echo Share only the two caller invites. Keep the optional notebook code private.
set "CUDA_VISIBLE_DEVICES=-1"
".venv\Scripts\python.exe" -X utf8 -u demo\host.py --classroom %*
if errorlevel 1 pause
