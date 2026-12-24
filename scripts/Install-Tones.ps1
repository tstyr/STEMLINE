# DawDreamer, which plays VST plugins, only exists as a Python module. Nothing else needs Python.
$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $projectRoot
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) { throw 'uv is required. Install it with: winget install --id astral-sh.uv -e; then reopen PowerShell.' }
$tonePython = Join-Path $projectRoot '.tones/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $tonePython)) {
    & uv venv --python 3.12 .tones
    if ($LASTEXITCODE -ne 0) { throw 'Tone environment creation failed.' }
}
& uv pip install --python $tonePython 'dawdreamer>=0.9,<0.10' 'numpy>=2,<3'
if ($LASTEXITCODE -ne 0) { throw 'Tone dependencies failed to install.' }
& $tonePython vst/host.py --probe
if ($LASTEXITCODE -ne 0) { throw 'Tone engine probe failed.' }
Write-Host 'Tone engine installed. Configure trusted local VST plugins and baseline states: docs/tone-matching.md'
Write-Host 'No VST, sample library, tone model, or trained model has been installed.'
