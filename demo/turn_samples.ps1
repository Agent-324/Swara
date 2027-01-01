# Local synthetic speech only. Do not store caller audio.
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Speech
$phrases = @{
    dram = "The computer uses D RAM to store data."
    vram = "The graphics card needs more V RAM for this model."
    long = "The graphics card in my computer has eight gigabytes of video memory and I would like to know whether we can run the entire translation system on this machine without buying another computer for our project."
}
foreach ($pair in $phrases.GetEnumerator()) {
    $speaker = [System.Speech.Synthesis.SpeechSynthesizer]::new()
    try {
        $speaker.SetOutputToWaveFile((Join-Path $PSScriptRoot "../.asr-panel/probe-$($pair.Key).wav"))
        $speaker.Speak($pair.Value)
    } finally { $speaker.Dispose() }
}
