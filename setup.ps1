$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
if (-not [Environment]::Is64BitOperatingSystem) { throw "Requires Windows x64" }
$env:PYTHONUTF8 = "1"
$env:UV_PYTHON_INSTALL_DIR = Join-Path $PSScriptRoot ".tools\python"
$env:UV_HTTP_TIMEOUT = "600"
$tools = New-Item -ItemType Directory -Path ".tools" -Force
$exe = Join-Path $tools.FullName "uv.exe"
$zip = Join-Path $tools.FullName "uv.zip"
if (-not (Test-Path -LiteralPath $exe)) {
    Write-Host "Downloading pinned uv installer..."
    $url = "https://github.com/astral-sh/uv/releases/download/0.8.22/uv-x86_64-pc-windows-msvc.zip"
    $ProgressPreference = "SilentlyContinue"
    Invoke-WebRequest -Uri $url -OutFile $zip -UseBasicParsing
    if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne "5049375aa2a5162f132b2c1cb992e25d42d47d934cab8c174dbe6f60973dcc12") { throw "uv SHA256 mismatch" }
    Expand-Archive -LiteralPath $zip -DestinationPath $tools.FullName -Force
}
$python = ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    & $exe venv --python 3.11 .venv
    if ($LASTEXITCODE -ne 0) { throw "Python environment setup failed" }
}
& $exe pip install --python $python -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw "Package installation failed" }
& $python -m drive smoke --backend fast
if ($LASTEXITCODE -ne 0) { throw "Fast environment smoke test failed" }
Set-Content -LiteralPath ".venv\roadlab-ready" -Value "1"
