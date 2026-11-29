<#
  Jeveration-VJ: sets up everything the app needs in its own folder, once. Start-Jeveration-VJ.cmd runs this on the
  first start; the models come later in the app (it asks before it downloads them).

    powershell -NoProfile -ExecutionPolicy Bypass -File setup\install.ps1 -App <Jeveration-VJ folder>

  - uv (the Python package manager by Astral, Apache-2.0/MIT): a pinned release from GitHub, checked against its
    SHA-256, into <App>\tools\uv.exe
  - Python 3.12 (standalone, from uv) into <App>\python
  - the packages of setup\vj.lock (exact versions with hashes, PyTorch 2.7.1 with CUDA 12.8) into <App>\.venv
  - Jeveration's inference code at its pinned commit (Apache-2.0, unmodified) into <App>\code

  Nothing is installed outside this folder, no admin rights are needed. Log: <App>\setup\install.log.
  Tests on a machine that has the packages already: set VJ_UV_CACHE to an existing uv cache, then nothing is
  downloaded twice and that cache is left alone.
  Only ASCII in this file: Windows PowerShell 5.1 reads scripts without a byte order mark as ANSI.
#>
param(
    [Parameter(Mandatory = $true)][string]$App
)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"   # Invoke-WebRequest is very slow with its progress bar
$App = (Resolve-Path $App).Path
Start-Transcript -Path (Join-Path $App "setup\install.log") -Append | Out-Null

$UvVersion = "0.11.19"
$UvSha256 = "1665fc8e37b5d70a134820d6d7891747471a2ac8bc940ee7af0b69fd03b28d61"
$PythonVersion = "3.12.13"
$JevCommit = "cf74be36efe522bdf49adc3326fe233190731812"

$tools = Join-Path $App "tools"
$uv = Join-Path $tools "uv.exe"
$venv = Join-Path $App ".venv"
$py = Join-Path $venv "Scripts\python.exe"
$env:UV_PYTHON_INSTALL_DIR = Join-Path $App "python"
$ownCache = -not $env:VJ_UV_CACHE
$env:UV_CACHE_DIR = if ($ownCache) { Join-Path $App ".uv-cache" } else { $env:VJ_UV_CACHE }
$env:UV_NO_CONFIG = "1"
$env:UV_PYTHON_PREFERENCE = "only-managed"
$env:UV_LINK_MODE = "copy"

function Step($text) { Write-Host "`n== $text" -ForegroundColor Cyan }
function Uv {
    # no 2>&1: uv writes its progress to stderr, and under "Stop" PowerShell 5.1 turns redirected stderr into errors
    & $uv @args
    if ($LASTEXITCODE -ne 0) { throw "uv $($args[0]) $($args[1]) failed (exit $LASTEXITCODE)" }
}
function Get-File($url, $out) {
    for ($i = 1; $i -le 3; $i++) {
        try {
            Invoke-WebRequest -UseBasicParsing $url -OutFile "$out.part"
            Move-Item -Force "$out.part" $out
            return
        } catch {
            if ($i -eq 3) { throw "Download failed: $url ($($_.Exception.Message))" }
            Write-Host "  retry in 5 s: $($_.Exception.Message)"
            Start-Sleep -Seconds 5
        }
    }
}

$code = 0
try {
    Write-Host "Jeveration-VJ setup in $App"
    $drive = [IO.DriveInfo]::new([IO.Path]::GetPathRoot($App))
    $freeGB = [Math]::Round($drive.AvailableFreeSpace / 1GB)
    if ($freeGB -lt 15) { throw "Only $freeGB GB free on $($drive.Name). The setup needs about 15 GB (and the models later about 20 GB)." }

    Step "uv $UvVersion"
    if (-not (Test-Path $uv)) {
        New-Item -ItemType Directory -Force $tools | Out-Null
        $zip = Join-Path $tools "uv.zip"
        Get-File "https://github.com/astral-sh/uv/releases/download/$UvVersion/uv-x86_64-pc-windows-msvc.zip" $zip
        $hash = (Get-FileHash -Algorithm SHA256 $zip).Hash.ToLower()
        if ($hash -ne $UvSha256) { Remove-Item $zip; throw "uv download has the wrong checksum ($hash)." }
        $tmp = Join-Path $tools "uv-x"
        Expand-Archive -Force $zip $tmp
        Copy-Item (Get-ChildItem -Recurse -Filter uv.exe $tmp | Select-Object -First 1).FullName $uv
        Remove-Item -Recurse -Force $tmp, $zip
    }
    Uv --version

    Step "Python $PythonVersion"
    # --no-bin/--no-registry: otherwise uv puts a python3.12.exe into ~\.local\bin and registers it in HKCU
    Uv python install --no-bin --no-registry $PythonVersion

    Step "Packages (PyTorch 2.7.1 with CUDA 12.8, Whisper, about 4 GB to download)"
    if (-not (Test-Path $py)) { Uv venv --python $PythonVersion $venv }
    Uv pip sync --python $py --require-hashes --index-strategy unsafe-best-match (Join-Path $App "setup\vj.lock")
    if ($ownCache) {
        Uv cache clean
        Remove-Item -Recurse -Force $env:UV_CACHE_DIR -ErrorAction SilentlyContinue
    }

    Step "Jeveration code ($($JevCommit.Substring(0, 12)))"
    $codeDir = Join-Path $App "code"
    if (-not (Test-Path (Join-Path $codeDir "jeveration\pipeline.py"))) {
        $zip = Join-Path $App "setup\jeveration.zip"
        Get-File "https://github.com/Carol-lyh/Jeveration/archive/$JevCommit.zip" $zip
        $tmp = Join-Path $App "setup\jeveration-x"
        Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
        Expand-Archive -Force $zip $tmp
        $top = (Get-ChildItem $tmp -Directory | Select-Object -First 1).FullName
        New-Item -ItemType Directory -Force $codeDir | Out-Null
        Copy-Item -Recurse -Force (Join-Path $top "jeveration") $codeDir
        foreach ($f in "LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md") {
            if (Test-Path (Join-Path $top $f)) { Copy-Item -Force (Join-Path $top $f) $codeDir }
        }
        Remove-Item -Recurse -Force $tmp, $zip
    }

    Step "Checking the installation"
    & $py -I -X utf8 -c "import torch, triton, fla, transformers, faster_whisper, soundcard; ok = torch.cuda.is_available(); print('PyTorch', torch.__version__, '| CUDA', ok, '|', torch.cuda.get_device_name(0) if ok else 'no NVIDIA GPU found')"
    if ($LASTEXITCODE -ne 0) { throw "The packages do not import (exit $LASTEXITCODE)." }
    Write-Host "`nJeveration-VJ is set up." -ForegroundColor Green
} catch {
    $code = 1
    Write-Host "`nSetup failed: $($_.Exception.Message)" -ForegroundColor Red
    Write-Host "Log: $(Join-Path $App 'setup\install.log'). Start Start-Jeveration-VJ.cmd again to retry."
} finally {
    Stop-Transcript | Out-Null
}
exit $code
