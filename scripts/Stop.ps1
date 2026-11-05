$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$pidPath = Join-Path $projectRoot '.data/server.pid'
if (-not (Test-Path -LiteralPath $pidPath)) { throw 'No server started by Start.ps1 is recorded. Stop a manual uvicorn session in its own terminal.' }
$serverPid = [int](Get-Content -LiteralPath $pidPath -Raw)
$serverProcess = Get-CimInstance Win32_Process -Filter "ProcessId=$serverPid"
if (-not $serverProcess) { Write-Host 'The recorded server is already stopped.'; exit 0 }
$expectedPython = (Resolve-Path -LiteralPath (Join-Path $projectRoot '.venv/Scripts/python.exe')).Path
if ($serverProcess.ExecutablePath -ne $expectedPython -or $serverProcess.CommandLine -notmatch 'uvicorn server\.app:app') {
    throw 'The recorded PID does not match this project server. It has not been stopped.'
}
# Windows venv launchers can keep the real Python server in a child process.
# Stop only children of this verified launcher that run the same app and arguments.
$serverChildren = @(Get-CimInstance Win32_Process | Where-Object {
    $_.ParentProcessId -eq $serverPid -and $_.CommandLine -match 'uvicorn server\.app:app'
})
foreach ($serverChild in $serverChildren) { Stop-Process -Id $serverChild.ProcessId -ErrorAction Stop }
Stop-Process -Id $serverPid -ErrorAction SilentlyContinue
Write-Host 'STEMLINE stopped. Remote jobs can continue on the provider; check its console if one was running.'
