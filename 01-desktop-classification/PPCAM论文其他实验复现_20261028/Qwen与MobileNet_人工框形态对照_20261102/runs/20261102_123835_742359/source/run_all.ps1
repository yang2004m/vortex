[CmdletBinding()]
param(
    [string]$Python = 'D:/classification/教师接口试测_20261023/.venv/Scripts/python.exe',
    [string]$ModelPath = '',
    [switch]$SmokeTest,
    [switch]$StrictGates
)
$ErrorActionPreference = 'Stop'
$taskRoot = $PSScriptRoot
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
$env:HF_HUB_DISABLE_TELEMETRY = '1'
$env:HF_HUB_OFFLINE = '1'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw 'Python runtime not found. Supply -Python with an existing CUDA PyTorch + Transformers runtime. No old environment is modified.'
}
$taskArguments = @('-B', (Join-Path $taskRoot 'run_all.py'))
if ($SmokeTest) { $taskArguments += '--smoke-test' }
if ($StrictGates) { $taskArguments += '--strict-gates' }
if ($ModelPath) { $taskArguments += @('--model-path', $ModelPath) }
& $Python @taskArguments
if ($LASTEXITCODE -ne 0) {
    throw "Experiment stopped with exit code $LASTEXITCODE. See the latest run folder for preserved evidence. No automatic restart."
}
