<#
  Builds Jeveration-Test-Setup-<Version>.exe in setup\build.

    powershell -NoProfile -ExecutionPolicy Bypass -File setup\build-setup.ps1 [-Version 1.0.0] [-ComfyZip <zip of v0.46.0>]

  Needs Inno Setup 6 (winget install JRSoftware.InnoSetup --scope user) and uv on PATH. Fetches the Jeveration code at
  its pinned commit and ComfyUI v0.46.0 from GitHub (kept in setup\build for the next build), puts them with the app,
  uv and the licenses into setup\build\stage and compiles jeveration-test.iss. Only ASCII in this file.
#>
param(
    [string]$Version = "1.0.0",
    [string]$ComfyZip = ""
)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$here = $PSScriptRoot
$root = Split-Path $here -Parent
$build = Join-Path $here "build"
$stage = Join-Path $build "stage"
$jevCommit = "cf74be36efe522bdf49adc3326fe233190731812"
$comfyTag = "v0.46.0"
$iscc = Join-Path $env:LOCALAPPDATA "Programs\Inno Setup 6\ISCC.exe"
if (-not (Test-Path $iscc)) { throw "Inno Setup missing: winget install JRSoftware.InnoSetup --scope user" }
$uvExe = (Get-Command uv -ErrorAction Stop).Source

function Get-Zip($url, $zip) {
    if (-not (Test-Path $zip)) {
        Write-Host "download $url"
        Invoke-WebRequest $url -OutFile "$zip.part"
        Move-Item "$zip.part" $zip
    }
}
function Expand-Top($zip, $dest) {
    # GitHub archives have one top folder; return its path after expanding
    $tmp = Join-Path $build ("x-" + [IO.Path]::GetFileNameWithoutExtension($zip))
    Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
    Expand-Archive $zip $tmp
    return (Get-ChildItem $tmp -Directory | Select-Object -First 1).FullName
}
function Copy-Tree($from, $to) {
    robocopy $from $to /E /XD __pycache__ .git .github /XF *.pyc /NFL /NDL /NJH /NJS /NP | Out-Null
    if ($LASTEXITCODE -ge 8) { throw "robocopy $from failed ($LASTEXITCODE)" }
}

New-Item -ItemType Directory -Force $build | Out-Null
Remove-Item -Recurse -Force $stage -ErrorAction SilentlyContinue
foreach ($d in "app", "setup", "tools", "upstream", "licenses", "comfyui") { New-Item -ItemType Directory -Force (Join-Path $stage $d) | Out-Null }

# the app and its setup
Copy-Item (Join-Path $root "app\*") (Join-Path $stage "app") -Exclude "__pycache__"
Remove-Item -Recurse -Force (Join-Path $stage "app\__pycache__") -ErrorAction SilentlyContinue
foreach ($f in "install.ps1", "stop.ps1", "jeveration.lock", "comfyui.lock") { Copy-Item (Join-Path $here $f) (Join-Path $stage "setup") }
Copy-Item (Join-Path $here "Jeveration-Test.cmd") $stage
Copy-Item $uvExe (Join-Path $stage "tools\uv.exe")
Copy-Item (Join-Path $here "licenses\uv\*") (Join-Path $stage "tools")
Copy-Item (Join-Path $root "LICENSE") (Join-Path $stage "licenses\LICENSE-Jeveration-Test.txt")
Copy-Item (Join-Path $root "THIRD_PARTY_NOTICES.md") (Join-Path $stage "licenses")

# Jeveration's inference code at the pinned commit, unmodified (Apache-2.0)
$jzip = Join-Path $build "jeveration-$($jevCommit.Substring(0, 12)).zip"
Get-Zip "https://github.com/Carol-lyh/Jeveration/archive/$jevCommit.zip" $jzip
$jtop = Expand-Top $jzip
Copy-Tree (Join-Path $jtop "jeveration") (Join-Path $stage "upstream\jeveration")
foreach ($f in "LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md", "README.md", "requirements.txt") { Copy-Item (Join-Path $jtop $f) (Join-Path $stage "upstream") }

# ComfyUI for the Qwen part, unmodified (GPL-3.0)
if (-not $ComfyZip) {
    $ComfyZip = Join-Path $build "comfyui-$comfyTag.zip"
    Get-Zip "https://github.com/comfyanonymous/ComfyUI/archive/refs/tags/$comfyTag.zip" $ComfyZip
}
$ctop = Expand-Top $ComfyZip
if (-not (Test-Path (Join-Path $ctop "main.py"))) { throw "no ComfyUI in $ComfyZip" }
Copy-Tree $ctop (Join-Path $stage "comfyui")
$cv = Get-Content (Join-Path $stage "comfyui\comfyui_version.py") | Select-String '__version__'
Write-Host "ComfyUI: $cv"

& $iscc "/DAppVersion=$Version" "/DStageDir=$stage" (Join-Path $here "jeveration-test.iss") | Out-Host
if ($LASTEXITCODE -ne 0) { throw "ISCC: exit $LASTEXITCODE" }
foreach ($d in Get-ChildItem $build -Directory -Filter "x-*") { Remove-Item -Recurse -Force $d.FullName }
$exe = Join-Path $build "Jeveration-Test-Setup-$Version.exe"
Write-Host ("Done: {0} ({1:N0} MB)" -f $exe, ((Get-Item $exe).Length / 1MB)) -ForegroundColor Green
