<#
.SYNOPSIS
  Verify every model in configs/default.yaml exists and pin revisions in models/manifest.json.
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\check_models.ps1
#>
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
& (Join-Path $Root ".venv\Scripts\python.exe") -m crisislink check-models
exit $LASTEXITCODE
