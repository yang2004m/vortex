$ErrorActionPreference = 'Stop'
$experimentRoot = [System.IO.Path]::GetFullPath($PSScriptRoot)
$pythonPath = 'D:\CodexEnvs\classification\python.exe'
$bindingPath = Join-Path $experimentRoot 'results\binding.json'
$p1Path = Join-Path $experimentRoot 'review\p1_acceptance.json'
if (-not (Test-Path -LiteralPath $bindingPath)) { throw 'Signed binding is required before launch.' }
$p1 = Get-Content -Encoding UTF8 -LiteralPath $p1Path -Raw | ConvertFrom-Json
if ($p1.status -ne 'PASS') { throw 'Independent P1 PASS is required before launch.' }
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
& $pythonPath -B (Join-Path $experimentRoot 'code\run_experiment.py') --verify
if ($LASTEXITCODE -ne 0) { throw 'Binding verification failed.' }
$processPath = Join-Path $experimentRoot 'process.json'
if (Test-Path -LiteralPath $processPath) {
    $old = Get-Content -Encoding UTF8 -LiteralPath $processPath -Raw | ConvertFrom-Json
    if ($old.pid) {
        $running = Get-CimInstance Win32_Process -Filter "ProcessId=$($old.pid)" -ErrorAction Stop
        if ($running) { throw "Original PID $($old.pid) still exists; launch refused." }
    }
}
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$stdout = Join-Path $experimentRoot "pipeline_${stamp}_stdout.log"
$stderr = Join-Path $experimentRoot "pipeline_${stamp}_stderr.log"
$runnerPath = Join-Path $experimentRoot 'code\run_experiment.py'
$child = Start-Process -FilePath $pythonPath -ArgumentList @('-B', ('"' + $runnerPath + '"'), '--run', '--device', 'cuda') -WorkingDirectory $experimentRoot -RedirectStandardOutput $stdout -RedirectStandardError $stderr -WindowStyle Hidden -PassThru
$launchRecord = [ordered]@{pid=$child.Id;created_local=(Get-Date -Format 'o');root=$experimentRoot;python=$pythonPath;stdout=$stdout;stderr=$stderr;binding_sha256=(Get-FileHash -Algorithm SHA256 -LiteralPath $bindingPath).Hash.ToLowerInvariant();window='Hidden'}
$launchRecord | ConvertTo-Json | Set-Content -Encoding UTF8 -LiteralPath (Join-Path $experimentRoot "launch_${stamp}.json")
$launchRecord | ConvertTo-Json | Set-Content -Encoding UTF8 -LiteralPath (Join-Path $experimentRoot 'launch.json')
$launchRecord | ConvertTo-Json
