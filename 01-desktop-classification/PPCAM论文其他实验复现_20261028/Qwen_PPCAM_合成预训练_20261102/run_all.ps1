[CmdletBinding()]
param([switch]$PreflightOnly,[switch]$UseSealedPreflight)
$ErrorActionPreference='Stop'
$env:PYTHONUTF8='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:HF_HUB_OFFLINE='1'
$env:HF_HUB_DISABLE_TELEMETRY='1'
$env:TOKENIZERS_PARALLELISM='false'
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
$taskConfig=Get-Content -LiteralPath (Join-Path $PSScriptRoot 'config.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$taskPython=$taskConfig.python
if (-not $UseSealedPreflight) {
    & $taskPython -B (Join-Path $PSScriptRoot 'pipeline.py') --preflight
    if ($LASTEXITCODE -ne 0) { throw 'Preflight failed. Evidence preserved; no automatic retry.' }
}
if (-not $PreflightOnly) {
    & $taskPython -B (Join-Path $PSScriptRoot 'pipeline.py') --execute
    $taskCode=$LASTEXITCODE
    $taskRun=Get-Content -LiteralPath (Join-Path $PSScriptRoot 'latest_run.json') -Raw -Encoding UTF8 | ConvertFrom-Json
    @{exit_code=$taskCode;utc=[DateTime]::UtcNow.ToString('o')} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $taskRun.run 'train_wrapper_exit.json') -Encoding UTF8
    if ($taskCode -ne 0) { throw 'Experiment failed. Check failure.json. No automatic retry or replay.' }
}
