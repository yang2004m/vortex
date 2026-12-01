# Restore the recoverably isolated files; no deletions and no overwrites.
$ErrorActionPreference='Stop'
$taskPlan=Get-Content -LiteralPath (Join-Path $PSScriptRoot 'cleanup_plan.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$taskRows=@(Get-Content -LiteralPath (Join-Path $PSScriptRoot 'quarantine_journal.jsonl') -Encoding UTF8 | ForEach-Object { $_ | ConvertFrom-Json } | Where-Object { $_.status -eq 'MOVED_RECOVERABLE' })
foreach($taskRow in $taskRows){
    $taskOriginal=[IO.Path]::GetFullPath($taskRow.source);$taskStored=[IO.Path]::GetFullPath($taskRow.destination);$taskOK=$false
    foreach($taskAllowed in $taskPlan.allowed_roots){
        $taskBase=[IO.Path]::GetFullPath($taskAllowed).TrimEnd('\');$taskQ=Join-Path $taskBase '_obsolete_quarantine_20261106'
        if($taskOriginal.StartsWith($taskBase+'\',[StringComparison]::OrdinalIgnoreCase) -and $taskStored.StartsWith($taskQ+'\',[StringComparison]::OrdinalIgnoreCase)){$taskOK=$true}
    }
    if(-not $taskOK -or [IO.Path]::GetPathRoot($taskStored) -ne [IO.Path]::GetPathRoot($taskOriginal)){throw 'Out-of-scope or cross-volume restore target.'}
    if(Test-Path -LiteralPath $taskOriginal){throw ('Original path already exists; no overwrite: '+$taskOriginal)}
    if((Get-Item -LiteralPath $taskStored).Length -ne $taskRow.bytes){throw ('Stored file missing/changed: '+$taskStored)}
}
foreach($taskRow in $taskRows){
    $taskParent=[IO.Path]::GetDirectoryName($taskRow.source)
    New-Item -ItemType Directory -Path $taskParent -Force | Out-Null
    Move-Item -LiteralPath $taskRow.destination -Destination $taskRow.source -ErrorAction Stop
    @{restored=$taskRow.source;from=$taskRow.destination;utc=[DateTime]::UtcNow.ToString('o')} | ConvertTo-Json -Compress | Add-Content -LiteralPath (Join-Path $PSScriptRoot 'restore_journal.jsonl') -Encoding UTF8
}
Write-Output ('Restored '+$taskRows.Count+' files. No model inference or training was performed.')
