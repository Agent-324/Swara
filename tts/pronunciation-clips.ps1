param([switch]$Decoder)
# New synthetic prompts, alternating speakers and delivery. No microphone input.
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Speech
$dir = Join-Path (Split-Path $PSScriptRoot -Parent) ".asr-panel/tts/refs"
New-Item -ItemType Directory -Force -Path $dir | Out-Null
$voice = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $names = @($voice.GetInstalledVoices() | Where-Object {$_.Enabled -and $_.VoiceInfo.Culture.Name -eq "en-US"} | ForEach-Object {$_.VoiceInfo.Name})
    if (!$names.Count) {throw "Install an English (US) voice."}
    $i = 0
    $file = if ($Decoder) {"decoder.tsv"} else {"pronunciation.tsv"}
    $prefix = if ($Decoder) {"decoder"} else {"pron"}
    foreach ($row in (Import-Csv (Join-Path $PSScriptRoot $file) -Encoding UTF8 -Delimiter "`t")) {
        $voice.SelectVoice($names[$i % $names.Count])
        $voice.Rate = @(0, 1, -1)[$i % 3]
        $pitch = @("+0%", "+12%", "-8%")[$i % 3]
        $voice.SetOutputToWaveFile((Join-Path $dir "$prefix-$i.wav"))
        $line = [System.Security.SecurityElement]::Escape($row.text)
        $voice.SpeakSsml("<speak version='1.0' xmlns='http://www.w3.org/2001/10/synthesis' xml:lang='en-US'><prosody pitch='$pitch'>$line</prosody></speak>")
        $voice.SetOutputToNull()
        $i++
    }
    Write-Output $names
} finally {$voice.Dispose()}
