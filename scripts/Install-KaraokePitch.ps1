param(
    [ValidateRange(0, 32)][int]$Device = 0,
    [string]$ModelFile
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$pitchDir = Join-Path $root '.data/rmvpe'
$python = Join-Path $pitchDir 'Scripts/python.exe'
$model = Join-Path $pitchDir 'rmvpe.onnx'
$checksum = '648E1A7BF3795F39498841D35C2A100AB4997C045E7D5ED555B02AEF0F3DFA32'
$revision = 'df25b8a1296f183d0bd8ddabeb616f0dcbf26d54'
$null = New-Item -Path $pitchDir -ItemType Directory -Force
if (!(Test-Path -LiteralPath $python)) {
    uv venv --python 3.12 $pitchDir
    if ($LASTEXITCODE) { throw 'Could not create the RMVPE environment.' }
}
uv pip install --python $python 'onnxruntime-directml==1.24.4' 'numpy>=2,<3' 'scipy>=1.13,<2' 'soundfile>=0.14,<1'
if ($LASTEXITCODE) { throw 'Could not install DirectML dependencies.' }
if (!(Test-Path -LiteralPath $model) -or (Get-FileHash -LiteralPath $model).Hash -ne $checksum) {
    $temporary = $model + '.partial'
    try {
        if ($ModelFile) {
            Copy-Item -LiteralPath $ModelFile -Destination $temporary
        } else {
            Invoke-WebRequest -Uri "https://huggingface.co/Scicom-intl/rmvpe-onnx/resolve/$revision/rmvpe.onnx" -OutFile $temporary
        }
        if ((Get-FileHash -LiteralPath $temporary).Hash -ne $checksum) { throw 'RMVPE model checksum mismatch.' }
        Move-Item -LiteralPath $temporary -Destination $model -Force
    } finally {
        if (Test-Path -LiteralPath $temporary) { Remove-Item -LiteralPath $temporary }
    }
}
Push-Location -LiteralPath $root
try {
    & $python -m server.karaoke_pitch $model ([string]$Device) --probe
    if ($LASTEXITCODE) { throw 'RMVPE could not run on the selected DirectML device.' }
    @{device = $Device} | ConvertTo-Json -Compress | Set-Content -LiteralPath (Join-Path $pitchDir 'directml.json') -Encoding ascii
} finally {
    Pop-Location
}
