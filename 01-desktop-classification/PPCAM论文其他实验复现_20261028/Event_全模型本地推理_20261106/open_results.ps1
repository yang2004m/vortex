param([switch]$Test)
$ErrorActionPreference='Stop'
$env:PYTHONUTF8='1';$env:PYTHONDONTWRITEBYTECODE='1'
$taskConfig=Get-Content -LiteralPath (Join-Path $PSScriptRoot 'runtime.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$taskArgs=@('-B',(Join-Path $PSScriptRoot 'review_server.py'),'--open')
if($Test){$taskArgs+='--test'}
& $taskConfig.python @taskArgs
if($LASTEXITCODE -ne 0){throw 'Could not open saved results. No inference was performed.'}
