param([switch]$NoBrowser, [ValidateRange(1,65535)][int]$Port = 8765)
$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$pythonExe = Join-Path $projectRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $pythonExe)) { throw 'Run scripts/Setup.ps1 first.' }
$dataRoot = Join-Path $projectRoot '.data'
$null = New-Item -ItemType Directory -Path $dataRoot -Force
$running = $false
$serverUrl = 'http://127.0.0.1:' + $Port
try {
    $health = Invoke-RestMethod -Uri ($serverUrl + '/api/health') -TimeoutSec 2
    if ($health.name -ne 'STEMLINE') { throw "Port $Port is used by a different app." }
    $running = $true
} catch {
    if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) {
        throw "Port $Port is already in use. Check the existing process."
    }
}
if (-not $running) {
    $env:STEMLINE_PORT = [string]$Port
    $env:PYTHONUTF8 = '1'
    $stdoutPath = Join-Path $dataRoot 'server.stdout.log'
    $stderrPath = Join-Path $dataRoot 'server.stderr.log'
    $process = Start-Process -FilePath $pythonExe -WorkingDirectory $projectRoot -WindowStyle Hidden -PassThru `
        -ArgumentList @('-m', 'uvicorn', 'server.app:app', '--host', '127.0.0.1', '--port', [string]$Port, '--workers', '1', '--proxy-headers', '--forwarded-allow-ips', '127.0.0.1') `
        -RedirectStandardOutput $stdoutPath -RedirectStandardError $stderrPath
    for ($attempt = 0; $attempt -lt 40; $attempt++) {
        Start-Sleep -Milliseconds 500
        if ($process.HasExited) { throw "Server stopped. See $stderrPath" }
        try {
            $health = Invoke-RestMethod -Uri ($serverUrl + '/api/health') -TimeoutSec 1
            if ($health.name -eq 'STEMLINE') { $running = $true; break }
        } catch { }
    }
    if (-not $running) { throw "Server not ready. See $stderrPath" }
    $process.Id | Set-Content -LiteralPath (Join-Path $dataRoot 'server.pid') -Encoding ascii
}
Write-Host ('STEMLINE: ' + $serverUrl)
if (-not $NoBrowser) {
    $configuration = Get-Content -LiteralPath (Join-Path $dataRoot 'config.json') -Raw -Encoding UTF8 | ConvertFrom-Json
    # Fragment is consumed and removed by the browser; it is not sent in HTTP requests.
    Start-Process -FilePath ($serverUrl + '/#key=' + $configuration.access_key) -WindowStyle Hidden
}
