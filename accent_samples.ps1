# Short evaluation excerpts from VoiceArena, CC BY 4.0.
# https://huggingface.co/datasets/VoiceArena/MonsoonASR-Open-ASR-leaderboard-en-IN
# https://creativecommons.org/licenses/by/4.0/
# Keep only audio and reference captions. Do not store speaker profiles.
param([string]$Destination = "$env:TEMP/voice-browser-check/accent-check")
$ErrorActionPreference = 'Stop'
$name = 'VoiceArena/MonsoonASR-Open-ASR-leaderboard-en-IN'
$base = "https://datasets-server.huggingface.co/rows?dataset=$name&config=default&split=test"
$used = @{}
foreach ($offset in 0,100) {
    $rows = (Invoke-RestMethod "$base&offset=$offset&length=100").rows
    $regions = @{}
    $lines = @()
    foreach ($row in $rows) {
        $a = $row.row
        if ($regions[$a.native_state] -or $used[$a.speaker_id] -or
            $a.audio_length_s -lt 2.5 -or $a.audio_length_s -gt 6) { continue }
        $used[$a.speaker_id] = $true
        $regions[$a.native_state] = $true
        if ($offset -gt 0) {
            New-Item -ItemType Directory -Path $Destination -Force | Out-Null
            $file = "en-$($row.row_idx).wav"
            Invoke-WebRequest $a.audio[0].src -OutFile (Join-Path $Destination $file)
            $lines += "$file`tauto`t$($a.text)"
        }
        if ($regions.Count -eq 12) { break }
    }
}
if (!$lines.Count) { throw 'No matching audio found' }
$lines | Set-Content (Join-Path $Destination 'test.tsv') -Encoding utf8
Write-Output "Prepared $($lines.Count) speakers in $Destination"
