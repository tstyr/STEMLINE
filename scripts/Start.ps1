param([switch]$NoBrowser)
$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$pythonExe = Join-Path $projectRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $pythonExe)) { throw 'Run scripts/Setup.ps1 first.' }
$dataRoot = Join-Path $projectRoot '.data'
$null = New-Item -ItemType Directory -Path $dataRoot -Force
$running = $false
try {
    $health = Invoke-RestMethod -Uri 'http://127.0.0.1:8765/api/health' -TimeoutSec 2
    if ($health.name -ne 'STEMLINE') { throw 'Port 8765 is used by a different app.' }
    $running = $true
} catch {
    if (Get-NetTCPConnection -LocalPort 8765 -State Listen -ErrorAction SilentlyContinue) {
        throw 'Port 8765 is already in use. Check the existing process.'
    }
}
if (-not $running) {
    $stdoutPath = Join-Path $dataRoot 'server.stdout.log'
    $stderrPath = Join-Path $dataRoot 'server.stderr.log'
    $process = Start-Process -FilePath $pythonExe -WorkingDirectory $projectRoot -WindowStyle Hidden -PassThru `
        -ArgumentList @('-m', 'uvicorn', 'server.app:app', '--host', '127.0.0.1', '--port', '8765', '--workers', '1', '--proxy-headers', '--forwarded-allow-ips', '127.0.0.1') `
        -RedirectStandardOutput $stdoutPath -RedirectStandardError $stderrPath
    for ($attempt = 0; $attempt -lt 40; $attempt++) {
        Start-Sleep -Milliseconds 500
        if ($process.HasExited) { throw "Server stopped. See $stderrPath" }
        try {
            $health = Invoke-RestMethod -Uri 'http://127.0.0.1:8765/api/health' -TimeoutSec 1
            if ($health.name -eq 'STEMLINE') { $running = $true; break }
        } catch { }
    }
    if (-not $running) { throw "Server not ready. See $stderrPath" }
    $process.Id | Set-Content -LiteralPath (Join-Path $dataRoot 'server.pid') -Encoding ascii
}
Write-Host 'STEMLINE: http://127.0.0.1:8765'
if (-not $NoBrowser) {
    $configuration = Get-Content -LiteralPath (Join-Path $dataRoot 'config.json') -Raw | ConvertFrom-Json
    # Fragment is consumed and removed by the browser; it is not sent in HTTP requests.
    Start-Process -FilePath ('http://127.0.0.1:8765/#key=' + $configuration.access_key) -WindowStyle Hidden
}
