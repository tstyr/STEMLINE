$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.tones/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    & (Join-Path $PSScriptRoot 'Install-Tones.ps1')
}
& $python (Join-Path $PSScriptRoot 'setup_audio_export.py')
if ($LASTEXITCODE -ne 0) { throw 'VST audio export setup failed.' }
