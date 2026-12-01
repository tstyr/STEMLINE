param([string]$PythonVersion = '3.12', [switch]$NoStart, [ValidateRange(1,65535)][int]$Port = 8765)
$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $projectRoot
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw 'uv is required. Install it with: winget install --id astral-sh.uv -e; then reopen PowerShell.'
}
& uv sync --frozen --python $PythonVersion
if ($LASTEXITCODE -ne 0) { throw 'Web environment installation failed.' }
Write-Host 'Web environment ready. AI inference is installed separately with Install-Engine.ps1.'
Write-Host 'Karaoke rendering uses the bundled FFmpeg. See docs/karaoke.md for model and optional AMF setup.'
if (-not $NoStart) { & (Join-Path $PSScriptRoot 'Start.ps1') -Port $Port }
