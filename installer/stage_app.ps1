<#
.SYNOPSIS
  Stage the app the installer ships: <Out>\app, from git-tracked files only.

.DESCRIPTION
  Extracts `git archive HEAD` (committed, tracked files only: never config.json, recordings or
  local models) to <Out>\app, removes what users do not need, and fetches the speaker models into
  <Out>\app\models with the runtime's Python. The Whisper model is not bundled: the app downloads
  it on first launch. Run installer\build_runtime.ps1 -Out <Out> first.

.EXAMPLE
  powershell -NoProfile -ExecutionPolicy Bypass -File installer\stage_app.ps1 -Out installer\build
#>
param(
    [Parameter(Mandatory = $true)][string]$Out,
    # Optional folder that already holds the two public speaker models (as download_models.py
    # leaves them); they are copied instead of downloaded. Only those two items are copied.
    [string]$SpeakerModelsFrom = ""
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$RepoRoot = Split-Path -Parent $PSScriptRoot
New-Item -ItemType Directory -Force -Path $Out | Out-Null
$Out = (Resolve-Path $Out).Path
$App = Join-Path $Out "app"
$RuntimePython = Join-Path $Out "runtime\python.exe"
if (-not (Test-Path $RuntimePython)) { throw "No runtime at $RuntimePython. Run build_runtime.ps1 first." }

# 1. Tracked files from HEAD only
if (Test-Path $App) { Remove-Item -Recurse -Force $App }
New-Item -ItemType Directory -Force -Path $App | Out-Null
$tar = Join-Path $Out "app.tar"
& git -C $RepoRoot archive --format=tar -o $tar HEAD
if ($LASTEXITCODE -ne 0) { throw "git archive failed ($LASTEXITCODE)" }
# Windows 10's own tar.exe; System32 first so a Git-for-Windows tar cannot misread C:\ paths
& "$env:SystemRoot\System32\tar.exe" -xf $tar -C $App
if ($LASTEXITCODE -ne 0) { throw "extracting the archive failed ($LASTEXITCODE)" }
Remove-Item -Force $tar

# 2. Remove development-only files
$drop = @("tests", "docs", "evals", "installer", ".claude", ".superpowers", ".gitignore",
          "requirements-dev.txt", "requirements-evals.txt")
foreach ($name in $drop) {
    $path = Join-Path $App $name
    if (Test-Path $path) { Remove-Item -Recurse -Force $path }
}

# 3. Speaker models, fetched with the runtime's own Python (the Whisper model comes on first launch).
#    download_models.py checks each download against its pinned SHA-256 and fails on a mismatch,
#    so nothing unchecked is staged. Files copied with -SpeakerModelsFrom are taken as they are
#    (a developer shortcut; build.ps1 never passes it).
$models = Join-Path $App "models"
if ($SpeakerModelsFrom) {
    New-Item -ItemType Directory -Force -Path $models | Out-Null
    foreach ($item in @("3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
                        "sherpa-onnx-pyannote-segmentation-3-0")) {
        $src = Join-Path $SpeakerModelsFrom $item
        if (Test-Path $src) { Copy-Item -Recurse -Force $src (Join-Path $models $item) }
    }
}
& $RuntimePython (Join-Path $App "scripts\download_models.py") --dest $models --no-whisper
if ($LASTEXITCODE -ne 0) { throw "download_models.py failed ($LASTEXITCODE)" }

$bytes = (Get-ChildItem -Path $App -Recurse -File | Measure-Object -Property Length -Sum).Sum
Write-Host ("app staged: {0} ({1:N0} MB)" -f $App, ($bytes / 1MB))
