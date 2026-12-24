param([string]$ModelFile)
$ErrorActionPreference = 'Stop'
$program = Join-Path $PSScriptRoot '../stemline.exe'
if (-not (Test-Path -LiteralPath $program)) { throw 'Run scripts/Setup.ps1 first.' }
$arguments = @('install', '--with', 'pitch')
if ($ModelFile) { $arguments += '--pitch-model', (Resolve-Path -LiteralPath $ModelFile).Path }
& $program @arguments
if ($LASTEXITCODE -ne 0) { throw 'Installation failed. See the message above.' }
