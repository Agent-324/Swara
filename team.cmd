@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
  echo Create the local Python environment first. See docs/dual-agent.md.
  exit /b 1
)
".venv\Scripts\python.exe" -X utf8 tools\team.py %*
set result=%errorlevel%
popd
exit /b %result%
