<#
  Jeveration-Test: sets up Python and the packages in the install folder. The models are downloaded later in the app
  (Models & settings).
  The setup runs this after copying the files and shows its progress in percent; "Repair Jeveration-Test" in the Start
  menu runs it again in a console with a progress bar.

    powershell -NoProfile -ExecutionPolicy Bypass -File install.ps1 -App <install folder> [-Gui] [-Pause]

  uv fetches a standalone Python 3.12 into <App>\python, the packages of setup\jeveration.lock (exact versions with
  hashes, PyTorch 2.7.1 with CUDA 12.8) into <App>\venv and those of setup\comfyui.lock (ComfyUI, PyTorch 2.14.1 with
  CUDA 13.0) into <App>\comfy-venv. -Gui: progress as lines "##PROGRESS <per mille> <status>|<detail>" on stdout for the
  setup window, no console UI. Log: <App>\install.log. Test installs on a machine that has the packages already: set
  JEVTEST_UV_CACHE to an existing uv cache, then nothing is downloaded twice and that cache is left alone.
  Only ASCII in this file: Windows PowerShell 5.1 reads scripts without a byte order mark as ANSI.
#>
param(
    [Parameter(Mandatory = $true)][string]$App,
    [switch]$Gui,
    [switch]$Pause
)
$ErrorActionPreference = "Stop"
$ProgressPreference = "Continue"
$App = (Resolve-Path $App).Path
try { $Host.UI.RawUI.WindowTitle = "Jeveration-Test setup" } catch { }
Start-Transcript -Path (Join-Path $App "install.log") -Append | Out-Null

$PythonVersion = "3.12.13"
$uv = Join-Path $App "tools\uv.exe"
$py = Join-Path $App "venv\Scripts\python.exe"
$comfyPy = Join-Path $App "comfy-venv\Scripts\python.exe"
$env:UV_PYTHON_INSTALL_DIR = Join-Path $App "python"
$ownCache = -not $env:JEVTEST_UV_CACHE
$env:UV_CACHE_DIR = if ($ownCache) { Join-Path $App ".uv-cache" } else { $env:JEVTEST_UV_CACHE }
$env:UV_NO_CONFIG = "1"
$env:UV_PYTHON_PREFERENCE = "only-managed"
$env:UV_LINK_MODE = "copy"

# Share of the whole run per part, after the amount downloaded: Python 0.1 GB, packages for Jeveration 3.5 GB
# (installed 5.8 GB), for ComfyUI 2.5 GB (installed 4.2 GB).
$range = @{ python = @(0, 3); jev = @(3, 58); comfy = @(58, 95); check = @(95, 100) }

function Report([double]$pct, [string]$status, [string]$detail = "") {
    $pct = [Math]::Max(0, [Math]::Min(100, $pct))
    if ($Gui) {
        [Console]::Out.WriteLine(("##PROGRESS {0} {1} - {2:N0} %|{3}" -f [int]($pct * 10), $status, $pct, $detail))
        [Console]::Out.Flush()
    } else {
        Write-Progress -Activity "Jeveration-Test setup" -Status ("{0} - {1:N0} %" -f $status, $pct) -PercentComplete ([int]$pct) -CurrentOperation $detail
    }
}
function Step($part, $status, $detail = "") {
    Write-Host "`n== $status" -ForegroundColor Cyan
    Report $range[$part][0] $status $detail
}
function Uv {
    # no 2>&1: uv writes its progress to stderr, and under "Stop" PowerShell 5.1 turns redirected stderr into errors
    & $uv @args
    if ($LASTEXITCODE -ne 0) { throw "uv $($args[0]) $($args[1]) failed (exit $LASTEXITCODE)" }
}
function Sync-Venv($part, $dir, $lock, $status, [double]$installedGB) {
    $exe = Join-Path $dir "Scripts\python.exe"
    if (-not (Test-Path $exe)) { Uv venv --python $PythonVersion $dir }
    # uv shows no progress when its output is not a console: measure what lands on the drive instead (downloaded and
    # unpacked into the cache, then copied into the venv: about twice the installed size; once with a given cache)
    $expect = $installedGB * $(if ($ownCache) { 2 } else { 1 })
    $drive = [IO.DriveInfo]::new([IO.Path]::GetPathRoot($App))
    $free0 = $drive.AvailableFreeSpace
    $log = Join-Path $App "setup\uv-$part"
    $argLine = "pip sync --python `"$exe`" --require-hashes --index-strategy unsafe-best-match `"$(Join-Path $App "setup\$lock")`""
    $p = Start-Process -FilePath $uv -ArgumentList $argLine -NoNewWindow -PassThru -RedirectStandardOutput "$log.out.txt" -RedirectStandardError "$log.err.txt"
    $null = $p.Handle  # keeps the exit code readable after the process ends
    $lo, $hi = $range[$part]
    while (-not $p.HasExited) {
        $grown = [Math]::Max(0, ($free0 - $drive.AvailableFreeSpace) / 1GB)
        $frac = [Math]::Min(0.97, $grown / $expect)
        Report ($lo + ($hi - $lo) * $frac) $status ("{0:N1} of about {1:N1} GB downloaded and unpacked" -f $grown, $expect)
        Start-Sleep -Milliseconds 1000
    }
    $p.WaitForExit()
    Get-Content "$log.out.txt", "$log.err.txt" -ErrorAction SilentlyContinue | ForEach-Object { Write-Host $_ }
    Remove-Item "$log.out.txt", "$log.err.txt" -ErrorAction SilentlyContinue
    if ($p.ExitCode -ne 0) { throw "uv pip sync $lock failed (exit $($p.ExitCode))" }
    Report $hi $status "done"
}

$code = 0
try {
    Write-Host "Jeveration-Test setup in $App"
    Step "python" "Python $PythonVersion"
    # --no-bin/--no-registry: otherwise uv puts a python3.12.exe into ~\.local\bin and registers it in HKCU
    Uv python install --no-bin --no-registry $PythonVersion

    Step "jev" "Packages for Jeveration (PyTorch 2.7.1 with CUDA 12.8, about 3.5 GB)"
    Sync-Venv "jev" (Join-Path $App "venv") "jeveration.lock" "Packages for Jeveration (PyTorch 2.7.1 with CUDA 12.8)" 5.8

    Step "comfy" "Packages for the final images (ComfyUI with PyTorch 2.14.1 and CUDA 13.0, about 2.5 GB)"
    Sync-Venv "comfy" (Join-Path $App "comfy-venv") "comfyui.lock" "Packages for the final images (ComfyUI, PyTorch 2.14.1 with CUDA 13.0)" 4.2
    if ($ownCache) {
        Uv cache clean
        Remove-Item -Recurse -Force $env:UV_CACHE_DIR -ErrorAction SilentlyContinue
    }

    Step "check" "Checking the installation"
    & $py -I -X utf8 -c "import torch, triton, fla, transformers; ok = torch.cuda.is_available(); print('Jeveration: PyTorch', torch.__version__, '| Triton', triton.__version__, '| CUDA', ok, '|', torch.cuda.get_device_name(0) if ok else 'no NVIDIA GPU found')"
    if ($LASTEXITCODE -ne 0) { throw "The Jeveration packages do not import (exit $LASTEXITCODE)." }
    & $comfyPy -s -E -c "import torch, comfy_kitchen; ok = torch.cuda.is_available(); print('Final images: PyTorch', torch.__version__, '| CUDA', ok)"
    if ($LASTEXITCODE -ne 0) { throw "The ComfyUI packages do not import (exit $LASTEXITCODE)." }
    Report 100 "Jeveration-Test is ready" "Start it and download the models in its Models & settings tab."
    Write-Host "`nJeveration-Test is ready. Start it from the Start menu; the models are downloaded in the app (Models & settings)." -ForegroundColor Green
} catch {
    $code = 1
    Write-Host "`nSetup failed: $($_.Exception.Message)" -ForegroundColor Red
    Write-Host "Log: $(Join-Path $App 'install.log'). 'Repair Jeveration-Test' in the Start menu tries again."
    if ($Gui) { [Console]::Out.WriteLine("##ERROR " + $_.Exception.Message); [Console]::Out.Flush() }
} finally {
    if (-not $Gui) { Write-Progress -Activity "Jeveration-Test setup" -Completed }
    Stop-Transcript | Out-Null
}
if ($Pause) { Read-Host "`nPress Enter to close" | Out-Null }
exit $code
