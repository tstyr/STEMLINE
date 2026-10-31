$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $projectRoot
& uv run python scripts/package.py
if ($LASTEXITCODE -ne 0) { throw 'Packaging failed.' }
