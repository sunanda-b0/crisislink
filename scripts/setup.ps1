<#
.SYNOPSIS
  One-time setup of the CrisisLink development environment on Windows.

.DESCRIPTION
  Creates .venv with Python 3.11 (falls back to 3.12 if 3.11 is not installed and
  -AllowPython312 is given), installs pinned requirements, installs the package in
  editable mode, creates .env from .env.example and installs the git pre-commit hooks.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
  powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -AllowPython312
#>
param(
    [switch]$AllowPython312,
    [switch]$Recreate
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

function Test-PyVersion([string]$v) {
    try { & py "-$v" --version *> $null; return ($LASTEXITCODE -eq 0) } catch { return $false }
}

if (-not (Get-Command py -ErrorAction SilentlyContinue)) {
    throw "Python launcher 'py' not found. Install Python 3.11: winget install Python.Python.3.11"
}
$PyVer = $null
if (Test-PyVersion "3.11") { $PyVer = "3.11" }
elseif ($AllowPython312 -and (Test-PyVersion "3.12")) {
    $PyVer = "3.12"
    Write-Warning "Python 3.11 not found; using 3.12. Project target is 3.11 (winget install Python.Python.3.11)."
}
else {
    throw "Python 3.11 not found. Install it (winget install Python.Python.3.11) or rerun with -AllowPython312."
}

if ($Recreate -and (Test-Path .venv)) { Remove-Item -Recurse -Force .venv }
if (-not (Test-Path .venv\Scripts\python.exe)) {
    Write-Host "Creating .venv with Python $PyVer ..."
    & py "-$PyVer" -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw "venv creation failed" }
}
$Py = Join-Path $Root ".venv\Scripts\python.exe"

Write-Host "Installing pinned requirements ..."
& $Py -m pip install --upgrade pip
& $Py -m pip install -r requirements-dev.txt
if ($LASTEXITCODE -ne 0) { throw "pip install failed" }
& $Py -m pip install -e . --no-deps
if ($LASTEXITCODE -ne 0) { throw "editable install failed" }

if (-not (Test-Path .env)) {
    Copy-Item .env.example .env
    Write-Host "Created .env from .env.example (add HF_TOKEN for gated models)."
}

if (Test-Path .git) {
    # `python -m` instead of pre-commit.exe: Smart App Control blocks pip's .exe launchers.
    & $Py -m pre_commit install
}

Write-Host ""
Write-Host "Setup complete. Next:"
Write-Host "  .\.venv\Scripts\Activate.ps1"
Write-Host "  python -m pytest"
Write-Host "  python -m crisislink info"
