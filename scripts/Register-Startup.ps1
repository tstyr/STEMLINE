param([ValidateRange(1,65535)][int]$Port = 8765)
$ErrorActionPreference = 'Stop'
$startPath = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot 'Start.ps1')).Path
$account = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
$action = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument ('-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File "' + $startPath + '" -NoBrowser -Port ' + $Port)
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $account
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit ([TimeSpan]::Zero)
Register-ScheduledTask -TaskName 'STEMLINE Web' -Action $action -Trigger $trigger -Settings $settings -Description 'Start the private STEMLINE web server at user logon.' -Force | Out-Null
Write-Host 'STEMLINE Web starts when this Windows user logs on. This is not a pre-logon Windows service.'
