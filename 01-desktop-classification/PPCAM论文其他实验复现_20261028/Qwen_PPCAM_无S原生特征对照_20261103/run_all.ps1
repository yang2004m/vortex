param([switch]$CheckOnly)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:HF_HUB_OFFLINE = '1'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
$config = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'config.json') -Raw -Encoding UTF8 | ConvertFrom-Json
if (-not (Test-Path -LiteralPath $config.python)) { throw 'Configured Python missing; no automatic environment substitution.' }
$entry = if ($CheckOnly) { 'runtime.py' } else { 'pipeline.py' }
& $config.python -B (Join-Path $PSScriptRoot $entry)
$result = $LASTEXITCODE
if ($result -ne 0) { throw "Stopped with exit $result. See checks/startup_diagnostics or the run logs. History preserved; no automatic retry." }
exit 0
