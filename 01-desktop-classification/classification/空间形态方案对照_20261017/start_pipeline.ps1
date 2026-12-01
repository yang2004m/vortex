$ErrorActionPreference='Stop'
$experimentRoot=[System.IO.Path]::GetFullPath($PSScriptRoot)
$runner=Join-Path $experimentRoot 'code\run_comparison.py'
$pythonExe='D:\CodexEnvs\classification\python.exe'
$bindingFile=Join-Path $experimentRoot 'results\binding.json'
$acceptanceFile=Join-Path $experimentRoot 'review\p1_acceptance.json'
if(-not (Test-Path -LiteralPath $bindingFile)) { throw 'No frozen experiment binding' }
$acceptance=Get-Content -LiteralPath $acceptanceFile -Raw -Encoding UTF8 | ConvertFrom-Json
if($acceptance.status -ne 'PASS') { throw 'Independent P1 has not passed' }
$running=@(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -and $_.CommandLine.Contains($runner) -and $_.CommandLine.Contains('--run') })
if($running.Count -gt 0) { throw ('Existing pipeline PID: '+($running.ProcessId -join ',')) }
$stdoutFile=Join-Path $experimentRoot 'pipeline_stdout.log'
$stderrFile=Join-Path $experimentRoot 'pipeline_stderr.log'
foreach($logFile in @($stdoutFile,$stderrFile)) {
    if(Test-Path -LiteralPath $logFile) {
        $archiveFile=[System.IO.Path]::GetFullPath((Join-Path $experimentRoot ('review\'+[System.IO.Path]::GetFileName($logFile)+'.before_'+[DateTime]::UtcNow.Ticks)))
        if(-not $archiveFile.StartsWith($experimentRoot+'\')) { throw 'Log archive escaped experiment root' }
        Move-Item -LiteralPath $logFile -Destination $archiveFile
    }
}
$env:PYTHONIOENCODING='utf-8'
$env:PYTHONDONTWRITEBYTECODE='1'
$process=Start-Process -FilePath $pythonExe -ArgumentList @('-B',('"'+$runner+'"'),'--run') -WorkingDirectory $experimentRoot -WindowStyle Hidden -RedirectStandardOutput $stdoutFile -RedirectStandardError $stderrFile -PassThru
$launch=[ordered]@{pid=$process.Id; launched_at_utc=[DateTime]::UtcNow.ToString('o'); root=$experimentRoot; executable=$pythonExe; runner=$runner; mode='--run'; hidden=$true; stdout=$stdoutFile; stderr=$stderrFile; launcher_sha256=(Get-FileHash -LiteralPath $PSCommandPath -Algorithm SHA256).Hash.ToLowerInvariant()}
$launch | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $experimentRoot 'launch.json') -Encoding UTF8
$launch | ConvertTo-Json -Depth 5
