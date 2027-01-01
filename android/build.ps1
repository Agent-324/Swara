# Builds an installable test APK with the local Android SDK and JDK 17.
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$root = (Get-Location).Path
$sdk = if ($env:ANDROID_HOME) { $env:ANDROID_HOME } else { Join-Path $env:LOCALAPPDATA "Android\Sdk" }
$tools = Join-Path $sdk "build-tools\34.0.0"
$android = Join-Path $sdk "platforms\android-34\android.jar"
$build = Join-Path $root ".asr-panel\android"
$folder = Join-Path $build ([Guid]::NewGuid().ToString("N"))
$keys = Join-Path $env:USERPROFILE ".android\debug.keystore"
New-Item -ItemType Directory -Force -Path "$folder\assets","$folder\classes" | Out-Null

function Invoke-SwaraBuildStep {
    param([string] $Executable, [string[]] $Parameters)
    & $Executable @Parameters
    if ($LASTEXITCODE -ne 0) {throw "$Executable failed ($LASTEXITCODE)"}
}

$env:PYTHONPATH = "demo;.asr-panel/modal-client;.asr-panel/demo-deps;.asr-panel/deps"
$url = (Get-Content -LiteralPath ".asr-panel/mobile-url.txt" -Raw).Trim()
if ($url -cnotmatch '^https://[a-z0-9-]+(\.[a-z0-9-]+)?\.modal\.run$') {throw "Check the deployed gateway URL."}
Set-Content -LiteralPath "$folder\Gateway.java" -Value ('package in.swara.call; final class Gateway { static final String URL = "' + $url + '"; }') -Encoding ascii
Invoke-SwaraBuildStep ".venv\Scripts\python.exe" @("-X","utf8","-c","from mobile import phone_page; from pathlib import Path; import sys; Path(sys.argv[1]).write_text(phone_page(),encoding='utf8')","$folder\assets\phone.html")
Invoke-SwaraBuildStep ".venv\Scripts\python.exe" @("-X","utf8","-c","from modal_call import Backend; from pathlib import Path; import sys; Path(sys.argv[1]).write_text(Backend.page(),encoding='utf8')","$folder\assets\join.html")
Copy-Item -LiteralPath demo/mic.js -Destination "$folder\assets\mic.js"
Invoke-SwaraBuildStep "$tools\aapt2.exe" @("compile","--dir","android/res","-o","$folder\res.zip")
Invoke-SwaraBuildStep "$tools\aapt2.exe" @("link","-I",$android,"--manifest","android/AndroidManifest.xml","-A","$folder\assets","-o","$folder\base.apk","$folder\res.zip")
Invoke-SwaraBuildStep javac.exe @("-encoding","UTF-8","--release","8","-classpath",$android,"-d","$folder\classes","$folder\Gateway.java","android/Invite.java","android/MainActivity.java","android/Owner.java")
Invoke-SwaraBuildStep javac.exe @("--release","8","-classpath","$folder\classes","-d",$folder,"android/InviteTest.java")
Invoke-SwaraBuildStep java.exe @("-cp","$folder;$folder\classes","in.swara.call.InviteTest")
Invoke-SwaraBuildStep jar.exe @("cf","$folder\code.jar","-C","$folder\classes",".")
Invoke-SwaraBuildStep "$tools\d8.bat" @("--lib",$android,"--min-api","26","--output",$folder,"$folder\code.jar")
Invoke-SwaraBuildStep jar.exe @("uf","$folder\base.apk","-C",$folder,"classes.dex")
Invoke-SwaraBuildStep "$tools\zipalign.exe" @("-f","4","$folder\base.apk","$folder\aligned.apk")
if (!(Test-Path -LiteralPath $keys)) {
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $keys) | Out-Null
    Invoke-SwaraBuildStep keytool.exe @("-genkeypair","-keystore",$keys,"-alias","androiddebugkey","-storepass","android","-keypass","android","-dname","CN=Android Debug,O=Android,C=US","-keyalg","RSA","-validity","10000")
}
Invoke-SwaraBuildStep "$tools\apksigner.bat" @("sign","--ks",$keys,"--ks-key-alias","androiddebugkey","--ks-pass","pass:android","--key-pass","pass:android","--out","$folder\Swara.apk","$folder\aligned.apk")
Invoke-SwaraBuildStep "$tools\apksigner.bat" @("verify","--verbose","$folder\Swara.apk")
Copy-Item -LiteralPath "$folder\Swara.apk" -Destination "$build\Swara.apk" -Force
Write-Output "$build\Swara.apk"
