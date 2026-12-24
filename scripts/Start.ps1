param([switch]$NoBrowser, [ValidateRange(1,65535)][int]$Port = 8765)
$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$program = Join-Path $projectRoot 'stemline.exe'
if (-not (Test-Path -LiteralPath $program)) { throw 'Run scripts/Setup.ps1 first.' }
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
    $stdoutPath = Join-Path $dataRoot 'server.stdout.log'
    $stderrPath = Join-Path $dataRoot 'server.stderr.log'
    $process = Start-Process -FilePath $program -WorkingDirectory $projectRoot -WindowStyle Hidden -PassThru `
        -ArgumentList @('serve', '--port', [string]$Port) -RedirectStandardOutput $stdoutPath -RedirectStandardError $stderrPath
    for ($attempt = 0; $attempt -lt 100; $attempt++) {
        Start-Sleep -Milliseconds 200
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
    Start-Process -FilePath $serverUrl -WindowStyle Hidden
}
