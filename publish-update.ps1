# Publish only explicitly staged, reviewed changes on this branch.
param([Parameter(Mandatory)][ValidateNotNullOrEmpty()][string]$Message)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

function Invoke-SwaraGit {
    $output = & git @args
    if ($LASTEXITCODE -ne 0) {
        throw "Git $($args[0]) failed. Check the command output before retrying."
    }
    return $output
}

$branch = Invoke-SwaraGit symbolic-ref --short HEAD
$remote = Invoke-SwaraGit config --get "branch.$branch.remote"
$ref = Invoke-SwaraGit config --get "branch.$branch.merge"
if ($remote -eq '.' -or $ref -notlike 'refs/heads/*') {
    throw 'This branch has no remote branch configured.'
}
$staged = @(Invoke-SwaraGit diff --cached --name-only)
if (!$staged.Count) { throw 'No changes staged.' }
if ($staged -match '(^|/)(\.env(\..*)?|\.asr-panel|\.venv|\.gama-env)(/|$)|\.(wav|mp3|flac|webm|pem|key|onnx|nemo|safetensors)$') {
    throw 'Remove private data, recordings or model files from the index before publishing.'
}
Invoke-SwaraGit diff --cached --check
$before = Invoke-SwaraGit rev-parse HEAD
$upstream = ((Invoke-SwaraGit ls-remote --exit-code $remote $ref) -split '\s+')[0]
if ($before -ne $upstream) {
    throw 'Local HEAD differs from the remote. Review the pending commits before publishing.'
}
Invoke-SwaraGit commit -m $Message
$commit = Invoke-SwaraGit rev-parse HEAD
Invoke-SwaraGit push $remote "${commit}:$ref"
$published = ((Invoke-SwaraGit ls-remote --exit-code $remote $ref) -split '\s+')[0]
if ($commit -ne $published) { throw 'The remote commit could not be verified.' }
Write-Output "Verified $remote/$($ref.Substring(11)) at $published"
