<#
.SYNOPSIS
  Build installer\output\EchoNotes-Setup.exe and its .sha256.

.DESCRIPTION
  1. Builds the private Python runtime into installer\build\runtime (build_runtime.ps1), but only
     when it is missing or -Rebuild is given: it downloads Python and about 2.3 GB of packages.
     -Rebuild is required after requirements.txt changes: without it the old packages are shipped.
  2. Stages the app from the committed files (HEAD) into installer\build\app (stage_app.ps1),
     downloading the two speaker models. Commit your changes first: uncommitted edits are not
     staged.
  3. Smoke-tests the runtime and app (smoke.py), then scans installer\build for secrets and
     personal files (check_staging.py). Either failing stops the build.
  4. Compiles installer\echo-notes.iss with Inno Setup 6 (iscc) and writes the SHA-256.

  Needs Inno Setup 6 (winget install --id JRSoftware.InnoSetup -e) and, for -Rebuild or a first
  build, a host Python 3.14 with pip. Compression takes a while (the runtime is 2.3 GB).

.EXAMPLE
  powershell -NoProfile -ExecutionPolicy Bypass -File installer\build.ps1
.EXAMPLE
  powershell -NoProfile -ExecutionPolicy Bypass -File installer\build.ps1 -Rebuild
#>
param(
    # Build the runtime again even when installer\build\runtime exists
    [switch]$Rebuild
)

$Version = "2.0.0"

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$Here = $PSScriptRoot
$Build = Join-Path $Here "build"
$Output = Join-Path $Here "output"
$Runtime = Join-Path $Build "runtime"
$RuntimePython = Join-Path $Runtime "python.exe"

function Find-Iscc {
    $cmd = Get-Command iscc -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $candidates = @(
        (Join-Path $env:LOCALAPPDATA "Programs\Inno Setup 6\ISCC.exe"),
        (Join-Path ${env:ProgramFiles(x86)} "Inno Setup 6\ISCC.exe"),
        (Join-Path $env:ProgramFiles "Inno Setup 6\ISCC.exe")
    )
    foreach ($c in $candidates) { if (Test-Path $c) { return $c } }
    throw "Inno Setup 6 not found. Install it: winget install --id JRSoftware.InnoSetup -e"
}
$Iscc = Find-Iscc

# 1. Runtime (slow; only when missing or asked for)
if ($Rebuild -or -not (Test-Path $RuntimePython)) {
    & (Join-Path $Here "build_runtime.ps1") -Out $Build
}
else {
    Write-Host "runtime exists, not rebuilt (pass -Rebuild to rebuild it): $Runtime"
}

# 2. App, from HEAD, with freshly downloaded speaker models
& (Join-Path $Here "stage_app.ps1") -Out $Build

# 3. Smoke test, then the secrets scan; either failing stops the build
Push-Location (Join-Path $Build "app")
try {
    & $RuntimePython (Join-Path $Here "smoke.py")
    if ($LASTEXITCODE -ne 0) { throw "smoke.py failed ($LASTEXITCODE)" }
}
finally { Pop-Location }

& $RuntimePython (Join-Path $Here "check_staging.py") $Build
if ($LASTEXITCODE -ne 0) { throw "check_staging.py found files or text that must not ship; build stopped" }

# 4. Compile the installer
New-Item -ItemType Directory -Force -Path $Output | Out-Null
$Exe = Join-Path $Output "EchoNotes-Setup.exe"
if (Test-Path $Exe) { Remove-Item -Force $Exe }
& $Iscc /Qp "/DAppVersion=$Version" (Join-Path $Here "echo-notes.iss")
if ($LASTEXITCODE -ne 0) { throw "iscc failed ($LASTEXITCODE)" }

$hash = (Get-FileHash -Algorithm SHA256 $Exe).Hash.ToLowerInvariant()
[IO.File]::WriteAllText("$Exe.sha256", "$hash  EchoNotes-Setup.exe`n", (New-Object Text.UTF8Encoding($false)))
$size = (Get-Item $Exe).Length
Write-Host ("built {0}: {1:N0} bytes ({2:N2} GB), version {3}" -f $Exe, $size, ($size / 1GB), $Version)
Write-Host "SHA-256 $hash"
