param([ValidateSet('CPU','Existing')][string]$Backend = 'CPU', [switch]$WithSeparation, [switch]$WithLyrics)
$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $projectRoot
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) { throw 'Install uv first.' }
$enginePython = Join-Path $projectRoot '.engine/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $enginePython)) {
    & uv venv --python 3.12 .engine
    if ($LASTEXITCODE -ne 0) { throw 'Engine environment creation failed.' }
}
if ($Backend -eq 'CPU') {
    & uv pip install --python $enginePython torch torchaudio --index-url 'https://download.pytorch.org/whl/cpu'
    if ($LASTEXITCODE -ne 0) { throw 'CPU PyTorch installation failed.' }
} else {
    & $enginePython -c 'import torch; assert torch.cuda.is_available(), "Install and validate AMD PyTorch in .engine first"; print(torch.__version__, torch.cuda.get_device_name(0))'
    if ($LASTEXITCODE -ne 0) { throw 'A working GPU PyTorch runtime is required for -Backend Existing.' }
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
& $enginePython -m server.engine --probe
if ($LASTEXITCODE -ne 0) { throw 'Engine probe failed.' }
Write-Host 'Accept the model licenses in your own Hugging Face account, then run:'
Write-Host '.\.engine\Scripts\hf.exe auth login'
Write-Host 'small: https://huggingface.co/MuScriptor/muscriptor-small'
Write-Host 'medium: https://huggingface.co/MuScriptor/muscriptor-medium'
Write-Host 'large: https://huggingface.co/MuScriptor/muscriptor-large'
Write-Host 'Model inference and GPU performance are not yet verified. Test a short clip in the UI.'
