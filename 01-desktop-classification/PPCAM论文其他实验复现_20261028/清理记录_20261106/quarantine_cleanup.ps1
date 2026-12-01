param([Parameter(Mandatory=$true)][string]$ExpectedPlanSHA256)
$ErrorActionPreference='Stop'
$taskRoot=$PSScriptRoot
$taskPlanPath=Join-Path $taskRoot 'cleanup_plan.json'
$taskHash=(Get-FileHash -LiteralPath $taskPlanPath -Algorithm SHA256).Hash.ToLowerInvariant()
if($taskHash -ne $ExpectedPlanSHA256.ToLowerInvariant()){throw 'Plan hash mismatch; no moves performed.'}
$taskPlan=Get-Content -LiteralPath $taskPlanPath -Raw -Encoding UTF8 | ConvertFrom-Json
$taskRoots=@($taskPlan.allowed_roots | ForEach-Object { [IO.Path]::GetFullPath($_).TrimEnd('\') })
$taskRetained=@($taskPlan.retained_models.path)+@($taskPlan.retained_related_source_stage_weights.path)
$taskJournal=Join-Path $taskRoot 'quarantine_journal.jsonl'
if(Test-Path -LiteralPath $taskJournal){throw 'Existing move journal: do not replay automatically.'}
if(Test-Path -LiteralPath (Join-Path $taskRoot 'deletion_receipt.json')){throw 'Unexpected prior deletion receipt.'}
$taskMappings=@()
foreach($taskCandidate in $taskPlan.candidates){
    $taskSource=[IO.Path]::GetFullPath($taskCandidate.path)
    if($taskSource -ne $taskCandidate.path){throw 'Non-canonical source.'}
    $taskSourceRoot=$null
    foreach($taskAllowed in $taskRoots){if($taskSource.StartsWith($taskAllowed+'\',[StringComparison]::OrdinalIgnoreCase)){$taskSourceRoot=$taskAllowed;break}}
    if(-not $taskSourceRoot -or $taskRetained -contains $taskSource){throw ('Protected/out-of-scope source: '+$taskSource)}
    foreach($taskProtected in $taskPlan.protected_roots){
        if($taskSource.StartsWith([IO.Path]::GetFullPath($taskProtected).TrimEnd('\')+'\',[StringComparison]::OrdinalIgnoreCase) -and $taskCandidate.reason -notlike 'redundant deployment archive*'){throw 'Protected source.'}
    }
    $taskInfo=Get-Item -LiteralPath $taskSource -Force
    if($taskInfo.PSIsContainer -or $taskInfo.Length -ne $taskCandidate.bytes){throw ('Source changed: '+$taskSource)}
    $taskWalk=$taskInfo
    while($taskWalk -and $taskWalk.FullName.Length -ge $taskSourceRoot.Length){
        if(($taskWalk.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0){throw 'Reparse source/ancestor.'}
        $taskWalk=if($taskWalk.PSIsContainer){$taskWalk.Parent}else{$taskWalk.Directory}
    }
    $taskRelative=$taskSource.Substring($taskSourceRoot.Length+1)
    $taskQuarantine=[IO.Path]::GetFullPath((Join-Path $taskSourceRoot '_obsolete_quarantine_20261106')).TrimEnd('\')
    $taskDestination=[IO.Path]::GetFullPath((Join-Path $taskQuarantine $taskRelative))
    if(-not $taskDestination.StartsWith($taskQuarantine+'\',[StringComparison]::OrdinalIgnoreCase)){throw 'Destination escaped quarantine.'}
    if([IO.Path]::GetPathRoot($taskSource) -ne [IO.Path]::GetPathRoot($taskDestination)){throw 'Cross-volume move prohibited.'}
    if(Test-Path -LiteralPath $taskDestination){throw 'Destination already exists; no overwrite.'}
    $taskMappings+=@{source=$taskSource;destination=$taskDestination;bytes=[long]$taskCandidate.bytes;reason=$taskCandidate.reason;volume=$taskCandidate.volume}
}
$taskMoved=0;$taskFailed=0;$taskBytes=[long]0
foreach($taskMapping in $taskMappings){
    try{
        $taskParent=[IO.Path]::GetDirectoryName($taskMapping.destination)
        New-Item -ItemType Directory -Path $taskParent -Force -ErrorAction Stop | Out-Null
        Move-Item -LiteralPath $taskMapping.source -Destination $taskMapping.destination -ErrorAction Stop
        if((Test-Path -LiteralPath $taskMapping.source) -or -not (Test-Path -LiteralPath $taskMapping.destination)){throw 'Move postcondition failed.'}
        $taskMoved++;$taskBytes+=$taskMapping.bytes;$taskRecord=@{}+$taskMapping;$taskRecord.status='MOVED_RECOVERABLE'
    }catch{$taskFailed++;$taskRecord=@{}+$taskMapping;$taskRecord.status='FAILED_PRESERVED';$taskRecord.error=$_.Exception.Message}
    $taskRecord.utc=[DateTime]::UtcNow.ToString('o')
    $taskRecord | ConvertTo-Json -Compress | Add-Content -LiteralPath $taskJournal -Encoding UTF8
    if((($taskMoved+$taskFailed)%100) -eq 0){Write-Output ('Recoverable moves: '+$taskMoved+'; preserved failures: '+$taskFailed)}
}
@{status=if($taskFailed -eq 0){'QUARANTINED_PENDING_POSTCHECK'}else{'PARTIAL_QUARANTINE_PENDING_POSTCHECK'};moved_files=$taskMoved;moved_bytes=$taskBytes;failed_files=$taskFailed;permanent_deletions=0;disk_space_freed_by_design=0;plan_sha256=$taskHash;utc=[DateTime]::UtcNow.ToString('o')} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $taskRoot 'quarantine_receipt.json') -Encoding UTF8
Get-Content -LiteralPath (Join-Path $taskRoot 'quarantine_receipt.json') -Raw -Encoding UTF8
