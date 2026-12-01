[CmdletBinding()]
param(
    [string]$Python = '',
    [switch]$CheckOnly
)
$ErrorActionPreference = 'Stop'
if (-not $Python) {
    $taskConfig = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'config.json') -Encoding UTF8 -Raw | ConvertFrom-Json
    $Python = $taskConfig.python_executable
}
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
$env:HF_HUB_OFFLINE = '1'
$env:HF_HUB_DISABLE_TELEMETRY = '1'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw 'Python runtime missing. No environment is installed or modified automatically.'
}
$taskArguments = @('-B', (Join-Path $PSScriptRoot 'pipeline.py'))
if ($CheckOnly) { $taskArguments += '--check-only' }
& $Python @taskArguments
if ($LASTEXITCODE -ne 0) {
    throw "Stopped with exit code $LASTEXITCODE. Evidence preserved; there is no automatic retry or resume."
}
