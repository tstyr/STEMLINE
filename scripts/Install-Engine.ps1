# The same DirectX 12 engine runs on NVIDIA and AMD GPUs and on the CPU, and includes separation and
# lyrics. -Backend, -WithSeparation and -WithLyrics are only accepted so that older commands work.
param([ValidateSet('Auto','NVIDIA','AMD','CPU','Existing')][string]$Backend = 'Auto', [switch]$WithSeparation, [switch]$WithLyrics, [switch]$WithBandModels)
$ErrorActionPreference = 'Stop'
$program = Join-Path $PSScriptRoot '../stemline.exe'
if (-not (Test-Path -LiteralPath $program)) { throw 'Run scripts/Setup.ps1 first.' }
foreach ($library in 'vcruntime140.dll', 'vcruntime140_1.dll', 'msvcp140.dll') {
    if (-not (Test-Path -LiteralPath (Join-Path ([Environment]::SystemDirectory) $library))) {
        throw 'The Microsoft Visual C++ runtime is missing. Install https://aka.ms/vs/17/release/vc_redist.x64.exe and run this script again.'
    }
}
$arguments = @('install')
# Drum weights: CC BY-NC-SA 4.0 (non-commercial). Bass weights: MIT. Downloaded from the authors.
if ($WithBandModels) { $arguments += '--with', 'band' }
& $program @arguments
if ($LASTEXITCODE -ne 0) { throw 'Installation failed. See the message above.' }
& $program check
if ($LASTEXITCODE -ne 0) { throw 'The engine cannot run. See the message above.' }
if ($Backend -eq 'CPU') { Write-Host 'Choose the CPU for each analysis in the UI.' }
Write-Host 'Accept the terms of the transcription model in your own Hugging Face account, then run: .\stemline.exe login'
Write-Host 'small: https://huggingface.co/MuScriptor/muscriptor-small'
Write-Host 'medium: https://huggingface.co/MuScriptor/muscriptor-medium'
Write-Host 'large: https://huggingface.co/MuScriptor/muscriptor-large'
Write-Host 'Test a short clip in the UI: the model itself has not been run yet.'
