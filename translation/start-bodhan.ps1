# Start only the local benchmark service. Stop it with Ctrl+C after the trial.
$ErrorActionPreference = "Stop"
$root = Join-Path (Split-Path $PSScriptRoot -Parent) ".asr-panel/mt"
$server = Join-Path $root "llama13/llama-server.exe"
$model = Join-Path $root "bodhan/indic-translate-Q4_K_M.gguf"
if (!(Test-Path -LiteralPath $server) -or !(Test-Path -LiteralPath $model)) {
    throw "Install the local llama.cpp runtime and Indic-Translate pack per translation/README.md."
}
# The client sends a fully rendered Gemma turn to /completion.
& $server -m $model -ngl 99 -c 2048 -np 1 --no-jinja --chat-template chatml --skip-chat-parsing --fit off -t 4 --host 127.0.0.1 --port 8794 --no-webui --no-warmup
if ($LASTEXITCODE) { throw "Local model server stopped with code $LASTEXITCODE" }
