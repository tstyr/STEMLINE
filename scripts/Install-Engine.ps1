param([ValidateSet('Auto','NVIDIA','AMD','CPU','Existing')][string]$Backend = 'Auto', [switch]$WithSeparation, [switch]$WithLyrics, [switch]$WithBandModels)
$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $projectRoot
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) { throw 'Install uv first.' }
$enginePython = Join-Path $projectRoot '.engine/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $enginePython)) {
    & uv venv --python 3.12 .engine
    if ($LASTEXITCODE -ne 0) { throw 'Engine environment creation failed.' }
}
$backendScript = Join-Path $PSScriptRoot 'gpu_backend.py'
if ($Backend -eq 'Auto' -and (& $enginePython $backendScript --installed) -eq 'True') {
    Write-Host 'Keeping the GPU PyTorch that already works in .engine.'
    $Backend = 'Existing'
}
$usesGpu = $Backend -eq 'Existing'
if ($Backend -ne 'Existing') {
    $planJson = & $enginePython $backendScript --backend $Backend
    if ($LASTEXITCODE -ne 0) { throw 'No matching GPU backend. See the message above.' }
    $plan = $planJson | ConvertFrom-Json
    Write-Host "PyTorch backend: $($plan.backend) / $($plan.device) ($($plan.reason))"
    if ($plan.backend -eq 'AMD') {
        # uv rejects the entry point "amdclang++" in AMD's rocm-sdk-core wheel; pip installs it.
        & uv pip install --python $enginePython pip numpy
        if ($LASTEXITCODE -ne 0) { throw 'pip installation failed.' }
        & $enginePython -m pip install --disable-pip-version-check --index-url $plan.index @($plan.packages)
    } else {
        & uv pip install --python $enginePython --index-url $plan.index @($plan.packages)
    }
    if ($LASTEXITCODE -ne 0) { throw "$($plan.backend) PyTorch installation failed." }
    $usesGpu = $plan.backend -ne 'CPU'
}
if ($usesGpu) {
    & $enginePython (Join-Path $PSScriptRoot 'Check-Gpu.py')
    if ($LASTEXITCODE -ne 0) { throw 'The GPU test failed. Update the GPU driver and retry, or run this script with -Backend CPU.' }
}
& uv pip install --python $enginePython 'muscriptor @ git+https://github.com/muscriptor/muscriptor.git@8a1ef88672cc23c26619adaff37ec48d82c0b906'
if ($LASTEXITCODE -ne 0) { throw 'MuScriptor installation failed.' }
& uv pip install --python $enginePython 'librosa>=0.11,<1' 'scipy>=1.13,<2'
if ($LASTEXITCODE -ne 0) { throw 'Part analysis dependencies failed to install.' }
# Separation is required by the default MIDI pipeline. Keep -WithSeparation for compatibility.
& uv pip install --python $enginePython 'demucs==4.0.1'
if ($LASTEXITCODE -ne 0) { throw 'Demucs installation failed.' }
if ($WithLyrics) {
    & uv pip install --python $enginePython 'stable-ts>=2.19,<3'
    if ($LASTEXITCODE -ne 0) { throw 'Lyrics engine installation failed.' }
}
if ($WithBandModels) {
    # Drum weights: CC BY-NC-SA 4.0 (non-commercial). Bass weights: MIT. Downloaded from the authors.
    & $enginePython -m server.band_models --install
    if ($LASTEXITCODE -ne 0) { throw 'Instrument model installation failed.' }
}
& $enginePython -m server.engine --probe
if ($LASTEXITCODE -ne 0) { throw 'Engine probe failed.' }
Write-Host 'Accept the model licenses in your own Hugging Face account, then run:'
Write-Host '.\.engine\Scripts\hf.exe auth login'
Write-Host 'small: https://huggingface.co/MuScriptor/muscriptor-small'
Write-Host 'medium: https://huggingface.co/MuScriptor/muscriptor-medium'
Write-Host 'large: https://huggingface.co/MuScriptor/muscriptor-large'
Write-Host 'Model inference and GPU performance are not yet verified. Test a short clip in the UI.'
