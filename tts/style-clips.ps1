# Two deliberately different deliveries of identical words from one synthetic voice.
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$dir = Join-Path (Split-Path $PSScriptRoot -Parent) '.asr-panel/tts/refs'
New-Item -ItemType Directory -Force -Path $dir | Out-Null
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $voice = $synth.GetInstalledVoices() | Where-Object { $_.Enabled -and $_.VoiceInfo.Culture.Name -eq 'en-US' } | Select-Object -First 1
    if (!$voice) {throw 'Install an English (US) speech voice.'}
    $synth.SelectVoice($voice.VoiceInfo.Name)
    foreach ($mode in 'slow','fast') {
        $pitch = if ($mode -eq 'slow') {'-10%'} else {'+15%'}
        $synth.Rate = if ($mode -eq 'slow') {-2} else {2}
        $synth.SetOutputToWaveFile((Join-Path $dir "$mode.wav"))
        $synth.SpeakSsml("<speak version='1.0' xmlns='http://www.w3.org/2001/10/synthesis' xml:lang='en-US'><prosody pitch='$pitch'>I sent you the link, but please don't open it now.</prosody></speak>")
        $synth.SetOutputToNull()
    }
    Write-Output $voice.VoiceInfo.Name
} finally {$synth.Dispose()}
