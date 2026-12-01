param([switch]$CheckOnly)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
$config = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'config.json') -Raw -Encoding UTF8 | ConvertFrom-Json
if (-not (Test-Path -LiteralPath $config.python)) { throw 'Configured Python missing. No environment substitution.' }
$entry = Join-Path $PSScriptRoot 'pipeline.py'
if ($CheckOnly) { & $config.python -B $entry --check-only } else { & $config.python -B $entry }
$result = $LASTEXITCODE
if ($result -ne 0) { throw "Stopped with exit $result. See checks/startup_diagnostics or runs/*/logs. No automatic retry; history preserved." }
exit 0
