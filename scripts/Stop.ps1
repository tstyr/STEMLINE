$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$pidPath = Join-Path $projectRoot '.data/server.pid'
if (-not (Test-Path -LiteralPath $pidPath)) { throw 'No server started by Start.ps1 is recorded. Stop a server that you started yourself in its own terminal.' }
$serverPid = [int](Get-Content -LiteralPath $pidPath -Raw)
$serverProcess = Get-CimInstance Win32_Process -Filter "ProcessId=$serverPid"
if (-not $serverProcess) { Write-Host 'The recorded server is already stopped.'; exit 0 }
if ($serverProcess.ExecutablePath -eq (Join-Path $projectRoot 'stemline.exe') -and $serverProcess.CommandLine -match ' serve ') {
    $app = ' serve '
} elseif ($serverProcess.ExecutablePath -eq (Join-Path $projectRoot '.venv\Scripts\python.exe') -and $serverProcess.CommandLine -match 'uvicorn server\.app:app') {
    # Version 0.4 and older, still running after an update.  Its real server is a child of this process.
    $app = 'uvicorn server\.app:app'
} else {
    throw 'The recorded PID does not match this project server. It has not been stopped.'
}
Get-CimInstance Win32_Process -Filter "ParentProcessId=$serverPid" | Where-Object { $_.CommandLine -match $app } | ForEach-Object { Stop-Process -Id $_.ProcessId }
# Running analyses end together with the server.
Stop-Process -Id $serverPid -ErrorAction SilentlyContinue
Wait-Process -Id $serverPid -Timeout 10 -ErrorAction SilentlyContinue
if (Get-Process -Id $serverPid -ErrorAction SilentlyContinue) { throw "Process $serverPid could not be stopped." }
Write-Host 'STEMLINE stopped. Remote jobs can continue on the provider; check its console if one was running.'
