$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$pidPath = Join-Path $projectRoot '.data/server.pid'
if (-not (Test-Path -LiteralPath $pidPath)) { throw 'No server started by Start.ps1 is recorded. Stop a server that you started yourself in its own terminal.' }
$serverPid = [int](Get-Content -LiteralPath $pidPath -Raw)
$serverProcess = Get-CimInstance Win32_Process -Filter "ProcessId=$serverPid"
if (-not $serverProcess) { Write-Host 'The recorded server is already stopped.'; exit 0 }
if ($serverProcess.ExecutablePath -ne (Join-Path $projectRoot 'stemline.exe') -or $serverProcess.CommandLine -notmatch ' serve ') {
    throw 'The recorded PID does not match this project server. It has not been stopped.'
}
# Running analyses end together with the server.
Stop-Process -Id $serverPid
Write-Host 'STEMLINE stopped. Remote jobs can continue on the provider; check its console if one was running.'
