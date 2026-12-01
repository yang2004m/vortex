param()
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:HF_HUB_OFFLINE = '1'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
$config = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'config.json') -Raw -Encoding UTF8 | ConvertFrom-Json
if (-not (Test-Path -LiteralPath $config.python)) { throw 'Configured Python missing; no environment substitution.' }
& $config.python -B (Join-Path $PSScriptRoot 'pipeline.py')
$result = $LASTEXITCODE
if ($result -ne 0) { throw "Experiment stopped with exit code $result. History preserved; no automatic retry." }
exit 0
