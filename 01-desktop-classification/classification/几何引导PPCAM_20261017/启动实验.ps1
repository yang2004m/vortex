$ErrorActionPreference = 'Stop'
$experimentRoot = $PSScriptRoot
$pythonPath = 'D:\CodexEnvs\classification\python.exe'
$entryPath = Join-Path $experimentRoot 'code\run_experiment.py'
$processPath = Join-Path $experimentRoot 'process.json'
if (Test-Path -LiteralPath $processPath) {
    throw 'An experiment process record already exists. Inspect PID and preserve logs before a verified resume; do not duplicate the run.'
}
if (-not (Test-Path -LiteralPath (Join-Path $experimentRoot 'results\binding.json'))) {
    throw 'Signed source/data binding is required. Complete independent P1 acceptance and --freeze first.'
}
$stdoutPath = Join-Path $experimentRoot 'pipeline_stdout.log'
$stderrPath = Join-Path $experimentRoot 'pipeline_stderr.log'
if ((Test-Path -LiteralPath $stdoutPath) -or (Test-Path -LiteralPath $stderrPath)) {
    throw 'Existing logs must be preserved before starting another process.'
}
$process = Start-Process -FilePath $pythonPath -ArgumentList @('-B', ('"' + $entryPath + '"'), '--run') -WorkingDirectory $experimentRoot -WindowStyle Hidden -RedirectStandardOutput $stdoutPath -RedirectStandardError $stderrPath -PassThru
$record = [PSCustomObject]@{
    status = 'launched'
    pid = $process.Id
    started_at_utc = [DateTime]::UtcNow.ToString('o')
    root = $experimentRoot
    entry = $entryPath
    executable = $pythonPath
    stdout = $stdoutPath
    stderr = $stderrPath
}
$record | ConvertTo-Json -Depth 4 | Out-File -LiteralPath (Join-Path $experimentRoot 'launcher.json') -Encoding utf8
$record | ConvertTo-Json -Depth 4
