param([switch]$NoStart, [ValidateRange(1,65535)][int]$Port = 8765)
$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $projectRoot
$program = Join-Path $projectRoot 'stemline.exe'
if (Test-Path -LiteralPath 'Cargo.toml') {
    if (Get-Command cargo -ErrorAction SilentlyContinue) {
        & cargo build --release --locked
        if ($LASTEXITCODE -ne 0) { throw 'Building STEMLINE failed. Rust on Windows needs the "Desktop development with C++" tools: https://aka.ms/vs/17/release/vs_BuildTools.exe' }
        $target = 'target'
        if ($env:CARGO_TARGET_DIR) { $target = $env:CARGO_TARGET_DIR }
        try { Copy-Item -LiteralPath (Join-Path $target 'release/stemline.exe') -Destination $program -Force }
        catch { throw 'stemline.exe is in use. Run scripts/Stop.ps1 and try again.' }
    } elseif (-not (Test-Path -LiteralPath $program)) {
        throw 'Building STEMLINE needs Rust. Install it with: winget install --id Rustlang.Rustup -e; then reopen PowerShell. A package made by Make-Package.ps1 already contains the program.'
    } else {
        Write-Warning 'Rust was not found, so stemline.exe was not rebuilt from these sources.'
    }
}
& (Join-Path $PSScriptRoot 'Install-Engine.ps1')
if (-not $NoStart) { & (Join-Path $PSScriptRoot 'Start.ps1') -Port $Port }
