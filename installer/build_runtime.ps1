<#
.SYNOPSIS
  Build the private Python runtime the installer ships: <Out>\runtime.

.DESCRIPTION
  Downloads the python.org embeddable Python 3.14.2 (amd64), checks its SHA-256, unzips it to
  <Out>\runtime, points its ._pth file at Lib\site-packages and ..\app, and installs
  requirements.txt into <Out>\runtime\Lib\site-packages with the host Python 3.14's pip, pinned to
  the tested versions in installer\constraints.txt. Packages
  must live there because backend\transcriber.py looks for the CUDA DLLs under
  sys.prefix\Lib\site-packages\nvidia, and sys.prefix of the embeddable Python is runtime\.

.EXAMPLE
  powershell -NoProfile -ExecutionPolicy Bypass -File installer\build_runtime.ps1 -Out installer\build
#>
param(
    [Parameter(Mandatory = $true)][string]$Out,
    # A Python 3.14 to run pip with. Default: the py launcher's 3.14, else python on PATH.
    [string]$HostPython = ""
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$PythonVersion = "3.14.2"
$ZipName = "python-$PythonVersion-embed-amd64.zip"
$ZipUrl = "https://www.python.org/ftp/python/$PythonVersion/$ZipName"
# SHA-256 of $ZipName. python.org's release page (https://www.python.org/downloads/release/python-3142/)
# lists only MD5 (85a5dcd0350f7ca4e2876295b0b281e3, which this file matches). The SHA-256 below was
# computed from an HTTPS download and equals the messageDigest in the release's Sigstore bundle
# ($ZipUrl.sigstore, signed by hugo@python.org): base64 8F4o0WHGsVr2Sny38ItKIrOmsD7ucbruJOpVezvdV5g=
$ZipSha256 = "f05e28d161c6b15af64a7cb7f08b4a22b3a6b03eee71baee24ea557b3bdd5798"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$Requirements = Join-Path $RepoRoot "requirements.txt"
# Exact versions the test suite passed with; see its header for how to regenerate it
$Constraints = Join-Path $PSScriptRoot "constraints.txt"
if (-not (Test-Path $Constraints)) { throw "Missing $Constraints" }

New-Item -ItemType Directory -Force -Path $Out | Out-Null
$Out = (Resolve-Path $Out).Path
$Download = Join-Path $Out "download"
$Runtime = Join-Path $Out "runtime"
$SitePackages = Join-Path $Runtime "Lib\site-packages"
New-Item -ItemType Directory -Force -Path $Download | Out-Null

function Resolve-HostPython {
    param([string]$Given)
    $probe = "import sys; print(sys.executable); print('%d.%d' % sys.version_info[:2])"
    $candidates = @()
    if ($Given) { $candidates += , @($Given) }
    else {
        if (Get-Command py -ErrorAction SilentlyContinue) { $candidates += , @("py", "-3.14") }
        if (Get-Command python -ErrorAction SilentlyContinue) { $candidates += , @("python") }
    }
    foreach ($c in $candidates) {
        $exe = $c[0]
        $rest = @()
        if ($c.Count -gt 1) { $rest = $c[1..($c.Count - 1)] }
        try { $lines = & $exe @rest -c $probe 2>$null } catch { continue }
        if ($LASTEXITCODE -eq 0 -and $lines -and $lines[1] -eq "3.14") { return $lines[0] }
    }
    throw "No host Python 3.14 found. Pass -HostPython <path to python.exe 3.14>."
}

# 1. Download and verify the embeddable zip
$Zip = Join-Path $Download $ZipName
if (-not (Test-Path $Zip)) {
    Write-Host "downloading $ZipUrl"
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    $partial = "$Zip.part"
    Invoke-WebRequest -Uri $ZipUrl -OutFile $partial -UseBasicParsing
    Move-Item -Force $partial $Zip
}
$actual = (Get-FileHash -Algorithm SHA256 $Zip).Hash.ToLowerInvariant()
if ($actual -ne $ZipSha256) {
    Remove-Item -Force $Zip
    throw "SHA-256 mismatch for ${ZipName}: got $actual, expected $ZipSha256. Deleted it; run again."
}
Write-Host "verified $ZipName"

# 2. Fresh runtime folder
if (Test-Path $Runtime) { Remove-Item -Recurse -Force $Runtime }
Expand-Archive -Path $Zip -DestinationPath $Runtime
New-Item -ItemType Directory -Force -Path $SitePackages | Out-Null

# 3. ._pth: the embeddable Python runs isolated, so it sees only these paths (relative to runtime\).
#    No "import site" line: with it, site adds the user's own
#    %APPDATA%\Python\Python314\site-packages (seen on the build machine), so whatever a user once
#    pip-installed there could shadow or break the app's packages. Nothing needs site: the packages
#    are on the path explicitly and pip installed no .pth files (smoke.py checks sys.path).
$pth = Join-Path $Runtime "python314._pth"
if (-not (Test-Path $pth)) { throw "python314._pth missing from $ZipName" }
$pthLines = @("python314.zip", ".", "Lib\site-packages", "..\app")
[IO.File]::WriteAllLines($pth, [string[]]$pthLines, (New-Object Text.UTF8Encoding($false)))

# 4. Install the app's packages with the host Python's pip, into the runtime
$py = Resolve-HostPython $HostPython
Write-Host "installing requirements with $py"
# pip's temporary downloads stay inside the build folder and are removed afterwards
$tmp = Join-Path $Out "tmp"
New-Item -ItemType Directory -Force -Path $tmp | Out-Null
$oldTmp = $env:TMP; $oldTemp = $env:TEMP
$env:TMP = $tmp; $env:TEMP = $tmp
try {
    & $py -m pip install --disable-pip-version-check --no-cache-dir --no-compile `
        --no-warn-script-location --target $SitePackages -r $Requirements -c $Constraints
    if ($LASTEXITCODE -ne 0) { throw "pip install failed ($LASTEXITCODE)" }
}
finally {
    $env:TMP = $oldTmp; $env:TEMP = $oldTemp
    Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
}

# 5. Drop what the installed app never uses: console-script launchers (they point at the host
#    Python) and bytecode caches (Python rebuilds them on the user's machine).
# Without "import site" a package's .pth file would be silently ignored, so stop if pip made one
$pthFiles = @(Get-ChildItem -Path $SitePackages -Filter "*.pth" -File)
if ($pthFiles.Count -gt 0) { throw "pip installed .pth files the runtime would ignore: $($pthFiles.Name -join ', ')" }
$bin = Join-Path $SitePackages "bin"
if (Test-Path $bin) { Remove-Item -Recurse -Force $bin }
Get-ChildItem -Path $Runtime -Recurse -Directory -Filter "__pycache__" |
    ForEach-Object { Remove-Item -Recurse -Force $_.FullName }

$bytes = (Get-ChildItem -Path $Runtime -Recurse -File | Measure-Object -Property Length -Sum).Sum
Write-Host ("runtime ready: {0} ({1:N0} MB)" -f $Runtime, ($bytes / 1MB))
