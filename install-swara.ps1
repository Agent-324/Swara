# Run from the configured Swara checkout. This never starts a GPU.
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
$desktop = [Environment]::GetFolderPath('Desktop')
$shortcut = Join-Path $desktop "Swara.lnk"
$py = (Resolve-Path ".venv\Scripts\python.exe").Path
$pythonw = (Resolve-Path ".venv\Scripts\pythonw.exe").Path
$launcher = (Resolve-Path "demo\launcher.py").Path
$cache = (Resolve-Path ".asr-panel").Path
$shell = New-Object -ComObject WScript.Shell
$link = $shell.CreateShortcut($shortcut)
if ((Test-Path -LiteralPath $shortcut) -and $link.Arguments -ne ('"' + $launcher + '"')) {
    throw "Another Swara shortcut already exists. Preserve it before installing."
}
foreach ($path in "modal-client\modal","demo-deps\segno","Swara-voice.zip","Swara-colab-synthetic-test.wav") {
    if (!(Test-Path -LiteralPath (Join-Path $cache $path))) {
        throw "Complete project-modal.cmd setup first. Missing $path"
    }
}
$env:PYTHONPATH = Join-Path $cache "modal-client"
$name = & $py -X utf8 -c "import modal; w=modal.Workspace.from_context(); w.hydrate(); print(w.name)"
if ($LASTEXITCODE -ne 0 -or !$name) {throw "Sign in to Modal first."}
$profile = Join-Path $cache "swara-workspace.txt"
if ((Test-Path -LiteralPath $profile) -and (Get-Content -LiteralPath $profile -Raw).Trim() -ne $name) {
    throw "Your current Modal workspace differs from the configured demo workspace."
}
Set-Content -LiteralPath $profile -Value $name -Encoding utf8
Add-Type -AssemblyName System.Drawing
$iconFile = Join-Path $cache "swara.ico"
$bmp = [Drawing.Bitmap]::new(128,128)
$g = [Drawing.Graphics]::FromImage($bmp)
$g.SmoothingMode = 'AntiAlias'
$g.FillEllipse([Drawing.SolidBrush]::new([Drawing.ColorTranslator]::FromHtml('#103C35')),2,2,124,124)
$pen = [Drawing.Pen]::new([Drawing.ColorTranslator]::FromHtml('#99F6CC'),9)
$pen.StartCap = $pen.EndCap = 'Round'
$heights = 10,23,14,36,20,26,8
for ($i=0; $i -lt 7; $i++) {
    $x = 25 + 13*$i
    $g.DrawLine($pen,$x,(64-$heights[$i]),$x,(64+$heights[$i]))
}
$icon = [Drawing.Icon]::FromHandle($bmp.GetHicon())
$file = [IO.File]::Create($iconFile)
try { $icon.Save($file) } finally { $file.Dispose(); $icon.Dispose(); $bmp.Dispose(); $g.Dispose(); $pen.Dispose() }
$link.TargetPath = $pythonw
$link.Arguments = '"' + $launcher + '"'
$link.WorkingDirectory = $PSScriptRoot
$link.Description = "Start Swara voice translation on Modal"
$link.IconLocation = $iconFile + ",0"
$link.Save()
Write-Output $shortcut
