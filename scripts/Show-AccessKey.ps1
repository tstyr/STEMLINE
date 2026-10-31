$ErrorActionPreference = 'Stop'
$configPath = Join-Path $PSScriptRoot '../.data/config.json'
if (-not (Test-Path -LiteralPath $configPath)) { throw 'Start STEMLINE on this PC first.' }
$configuration = Get-Content -LiteralPath $configPath -Raw | ConvertFrom-Json
Write-Host 'STEMLINE access key (private; enter it only in your own STEMLINE login screen):'
Write-Host $configuration.access_key
