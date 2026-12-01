param([switch]$Test,[switch]$NoBrowser)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$taskConfig = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'runtime.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$taskPython = $taskConfig.python
if (-not (Test-Path -LiteralPath $taskPython)) { throw 'The tested local Qwen Python runtime is missing.' }
$taskArgs = @('-B', (Join-Path $PSScriptRoot 'infer.py'))
if ($Test) { $taskArgs += '--test' }
& $taskPython @taskArgs
if ($LASTEXITCODE -ne 0) { throw 'Inference stopped. Read the newest failure.json. No automatic retry and no training was started.' }
$viewerArgs = @('-B', (Join-Path $PSScriptRoot 'review_server.py'), '--open')
if ($Test) { $viewerArgs += '--test' }
if ($NoBrowser) { $viewerArgs += '--no-browser' }
& $taskPython @viewerArgs
if ($LASTEXITCODE -ne 0) { throw 'Inference results are saved, but the viewer did not open. Read server.stderr.log.' }
