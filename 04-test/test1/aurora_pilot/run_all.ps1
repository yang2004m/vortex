param([Parameter(Mandatory=$true)][string]$OutputDirectory)

$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8 = '1'
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root 'Qwen_Model_Kit\python.bat'
$script = Join-Path $PSScriptRoot 'run_pilot.py'
$run = [IO.Path]::GetFullPath($OutputDirectory)
$model = Join-Path $PSScriptRoot 'models\grounding-dino-tiny-a2bb814d\model.safetensors'
$hash = '1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3'
if (-not (Test-Path -LiteralPath $model) -or (Get-FileHash -LiteralPath $model).Hash.ToLowerInvariant() -ne $hash) {
    throw 'Missing or invalid Grounding DINO checkpoint; see README.md.'
}
if (Test-Path -LiteralPath (Join-Path $run '00_inputs\manifest.json')) {
    throw 'Use a fresh output directory for a reproducibility run.'
}
$logs = Join-Path $run 'logs'
New-Item -ItemType Directory -Path $logs -Force | Out-Null
foreach ($stage in @('prepare','retrieve','describe','detect','rerank','report','audit')) {
    $log = Join-Path $logs "$stage.log"
    if ($stage -eq 'audit') {
        $audit = Join-Path $PSScriptRoot 'audit_run.py'
        & $python -B $audit $run 2>&1 | Tee-Object -FilePath $log
    } else {
        & $python -B $script $stage --out $run 2>&1 | Tee-Object -FilePath $log
    }
    if ($LASTEXITCODE -ne 0) { throw "Stage $stage failed; see $log." }
}
