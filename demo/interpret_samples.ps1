# Generate only test speech. Labels and timing markers stay out of the recognizer.
$ErrorActionPreference="Stop"
$folder=Join-Path $PSScriptRoot "../.asr-panel/interpret"
New-Item -ItemType Directory -Force -Path $folder | Out-Null
Add-Type -AssemblyName System.Speech
$lines=Get-Content -LiteralPath "$PSScriptRoot/interpret_samples.tsv" -Encoding UTF8
for ($i=0;$i -lt $lines.Count;$i++) {
    $s=[System.Speech.Synthesis.SpeechSynthesizer]::new()
    try {
        $s.Rate=-1
        $s.SetOutputToWaveFile((Join-Path $folder "en-$i.wav"))
        $s.Speak($lines[$i].Split([char]9)[0])
    } finally {$s.Dispose()}
}
