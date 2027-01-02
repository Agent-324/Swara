@echo off
setlocal
cd /d "%~dp0"
if exist ".swara-agent" (
    echo Use the main Swara checkout for live calls.
    exit /b 1
)
set "CUDA_VISIBLE_DEVICES=-1"
set "PYTHONPATH=%CD%\.asr-panel\modal-client"
set "PY=.venv\Scripts\python.exe"
if not exist ".asr-panel\modal-client\modal\__init__.py" (
    uv pip install --python "%PY%" --target .asr-panel\modal-client modal==1.7.1 || goto failed
)
"%PY%" -m modal token info >nul 2>&1
if errorlevel 1 (
    echo Modal login missing or expired. Open the link below in your signed-in browser.
    set "BROWSER=unused-browser %%s"
    set "COLUMNS=180"
    "%PY%" -u -m modal token new --expires-in 12h || goto failed
    set "BROWSER="
)
"%PY%" -m modal profile current || goto failed
if not exist ".asr-panel\Swara-colab-synthetic-test.wav" (
    powershell -NoProfile -Command "Add-Type -AssemblyName System.Speech; $s=New-Object System.Speech.Synthesis.SpeechSynthesizer; $s.SetOutputToWaveFile((Join-Path (Get-Location) '.asr-panel\Swara-colab-synthetic-test.wav')); $s.Speak('Hello, the library closes at four this afternoon.'); $s.Dispose()" || goto failed
)
"%PY%" -X utf8 -u demo\modal_call.py %* && exit /b 0
:failed
echo Swara did not start. Check login, free credits, model files and ports 8778 and 8779.
pause
exit /b 1
