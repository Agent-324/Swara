# Generate only the English prompts. No microphone or network access.
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Speech
$dir = Join-Path (Split-Path $PSScriptRoot -Parent) ".asr-panel/live-mt"
New-Item -ItemType Directory -Force -Path $dir | Out-Null
$cases = Import-Csv (Join-Path $PSScriptRoot "calls.tsv") -Delimiter "`t"
$voice = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $names = @($voice.GetInstalledVoices() | Where-Object {$_.Enabled -and $_.VoiceInfo.Culture.Name -like "en-*"} | ForEach-Object {$_.VoiceInfo.Name})
    if (!$names.Count) {throw "An installed English speech voice is required."}
    foreach ($i in 13,14,15,16,17,18,25,26,27,28,29,30) {
        $case = $cases[$i-1]
        $voice.SelectVoice($names[$i % $names.Count])
        $voice.SetOutputToWaveFile((Join-Path $dir "en-$i.wav"))
        $prompt = New-Object System.Speech.Synthesis.PromptBuilder
        if ($case.previous) {
            $prompt.AppendText($case.previous)
            $prompt.AppendBreak([TimeSpan]::FromMilliseconds(1250))
        }
        $prompt.AppendText($case.current)
        $voice.Speak($prompt)
        $voice.SetOutputToNull()
    }
} finally { $voice.Dispose() }
