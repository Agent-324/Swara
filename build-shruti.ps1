# Build locally with MinGW-w64. Headers are cached outside Git and hash checked.
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
$include = ".asr-panel/ort-1.32"
New-Item -ItemType Directory -Force -Path $include | Out-Null
$url = "https://raw.githubusercontent.com/microsoft/onnxruntime/v1.32.0/include/onnxruntime/core/session"
$headers = @{
    "onnxruntime_c_api.h" = "4A8DF643E1667147DB6A9DE16570AAC452CC17FB2423984530C964363D6FF5F8"
    "onnxruntime_ep_c_api.h" = "7CA769301114BAEB8CB7E0AED901B44A0B3726079FD908DAADA68FB47BD33BB2"
    "onnxruntime_error_code.h" = "5CE3B054E798ECED8D14F5B86E98692FD33470463F96194CE0700A2D53DD8721"
}
foreach ($name in $headers.Keys) {
    $file = Join-Path $include $name
    if (-not (Test-Path -LiteralPath $file)) {
        Invoke-WebRequest -Uri "$url/$name" -OutFile $file
    }
    if ((Get-FileHash -LiteralPath $file).Hash -ne $headers[$name]) {
        throw "Unexpected ONNX Runtime header content in $file"
    }
}
gcc.exe -O3 -fno-math-errno -shared -static-libgcc "-I$include" shruti_mix.c -o "$include/mix.dll"
if ($LASTEXITCODE) { throw "Mixer build failed" }
$env:PYTHONPATH = ".asr-panel/adaptdeps"
& .venv/Scripts/python.exe -X utf8 build_shruti.py
if ($LASTEXITCODE) { throw "Decoder build failed" }
Copy-Item -LiteralPath "$include/mix.dll" -Destination shruti/mix.dll
