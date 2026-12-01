[CmdletBinding()]
param([string]$Python='', [switch]$CheckOnly, [switch]$ContinueRemaining)
$ErrorActionPreference='Stop'
if (-not $Python) {
    $taskConfig=Get-Content -LiteralPath (Join-Path $PSScriptRoot 'config.json') -Encoding UTF8 -Raw | ConvertFrom-Json
    $Python=$taskConfig.python_executable
}
$env:PYTHONUTF8='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
$env:HF_HUB_OFFLINE='1'
$env:HF_HUB_DISABLE_TELEMETRY='1'
if ($CheckOnly) { $env:CUDA_VISIBLE_DEVICES='' } else { $env:CUDA_VISIBLE_DEVICES='0' }
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) { throw 'Python runtime missing; no automatic install.' }
$taskArgs=@('-B',(Join-Path $PSScriptRoot 'experiment.py'))
if ($CheckOnly) { $taskArgs+='--check-only' }
if ($ContinueRemaining) { $taskArgs+='--continue-remaining' }
& $Python @taskArgs
if ($LASTEXITCODE -ne 0) { throw "Stopped with exit $LASTEXITCODE. Evidence preserved; no automatic retry/resume." }
