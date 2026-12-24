# Packs the program with what it needs at run time, never user audio, keys, environments or models.
$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $projectRoot
& cargo build --release --locked
if ($LASTEXITCODE -ne 0) { throw 'Building STEMLINE failed.' }
$target = 'target'
if ($env:CARGO_TARGET_DIR) { $target = $env:CARGO_TARGET_DIR }
$version = (Select-String -LiteralPath Cargo.toml -Pattern '^version = "(.+)"').Matches[0].Groups[1].Value
$null = New-Item -ItemType Directory -Path output -Force
$package = Join-Path $projectRoot "output/stemline-$version.zip"
if (Test-Path -LiteralPath $package) { Remove-Item -LiteralPath $package }
# Only files that Git knows, so that nothing private can slip in.
$files = @(& git ls-files -- README.md Start-STEMLINE.bat .dockerignore cloud docs evaluation scripts vst web)
if ($LASTEXITCODE -ne 0 -or -not $files) { throw 'Packing needs a Git checkout.' }
Add-Type -AssemblyName System.IO.Compression, System.IO.Compression.FileSystem
$archive = [System.IO.Compression.ZipFile]::Open($package, 'Create')
try {
    $null = [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($archive, (Resolve-Path -LiteralPath (Join-Path $target 'release/stemline.exe')).Path, 'stemline.exe')
    foreach ($file in $files) { $null = [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($archive, (Join-Path $projectRoot $file), $file) }
} finally { $archive.Dispose() }
Write-Host $package
