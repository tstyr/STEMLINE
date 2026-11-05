param([ValidateRange(1,65535)][int]$Port = 8765)
$ErrorActionPreference = 'Stop'
if (-not (Get-Command tailscale -ErrorAction SilentlyContinue)) {
    throw 'Install Tailscale on the processing PC and your own client devices, then sign in.'
}
$statusText = & tailscale status --json
if ($LASTEXITCODE -ne 0) { throw 'Tailscale status failed.' }
$status = $statusText | ConvertFrom-Json
if ($status.BackendState -ne 'Running') {
    throw 'Sign in using the Tailscale app on this PC, then rerun this script.'
}
& (Join-Path $PSScriptRoot 'Start.ps1') -NoBrowser -Port $Port
& tailscale serve --bg ('http://127.0.0.1:' + $Port)
if ($LASTEXITCODE -ne 0) { throw 'Tailscale Serve setup failed. Complete the HTTPS consent in your browser and rerun.' }
& tailscale serve status
Write-Host 'Open the displayed HTTPS URL from a device signed into your tailnet.'
Write-Host 'Use scripts/Show-AccessKey.ps1 on this PC to obtain the app access key.'
Write-Host 'This script does not enable Funnel or change the router firewall.'
