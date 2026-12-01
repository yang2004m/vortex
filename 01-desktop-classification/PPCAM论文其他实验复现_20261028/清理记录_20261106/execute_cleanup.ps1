param([Parameter(Mandatory=$true)][string]$ExpectedPlanSHA256)
$ErrorActionPreference='Stop'
$taskRoot=$PSScriptRoot
$taskPlanPath=Join-Path $taskRoot 'cleanup_plan.json'
$taskActualHash=(Get-FileHash -LiteralPath $taskPlanPath -Algorithm SHA256).Hash.ToLowerInvariant()
if($taskActualHash -ne $ExpectedPlanSHA256.ToLowerInvariant()){throw 'Cleanup plan SHA mismatch; nothing deleted.'}
$taskPlan=Get-Content -LiteralPath $taskPlanPath -Raw -Encoding UTF8 | ConvertFrom-Json
if($taskPlan.status -ne 'PREPARED_NOT_DELETED'){throw 'Plan not prepared.'}
if(Test-Path -LiteralPath (Join-Path $taskRoot 'deletion_receipt.json')){throw 'Deletion receipt exists; no automatic repeated execution.'}
$taskAllowed=@($taskPlan.allowed_roots | ForEach-Object { [IO.Path]::GetFullPath($_).TrimEnd('\') })
$taskProtected=@($taskPlan.protected_roots | ForEach-Object { [IO.Path]::GetFullPath($_).TrimEnd('\') })
$taskRetained=@($taskPlan.retained_models | ForEach-Object { [IO.Path]::GetFullPath($_.path) })
function Test-TaskUnder([string]$Value,[string]$Root){return $Value.StartsWith($Root+'\',[StringComparison]::OrdinalIgnoreCase)}

# Validate the complete explicit FILE list before the first mutation. No recursive deletion.
foreach($taskCandidate in $taskPlan.candidates){
    $taskPath=[IO.Path]::GetFullPath($taskCandidate.path)
    if($taskPath -ne $taskCandidate.path){throw 'Non-canonical target in plan.'}
    $taskParentRoot=$null
    foreach($taskAllowedRoot in $taskAllowed){if(Test-TaskUnder $taskPath $taskAllowedRoot){$taskParentRoot=$taskAllowedRoot;break}}
    if(-not $taskParentRoot){throw ('Target outside authorized roots: '+$taskPath)}
    if($taskRetained -contains $taskPath){throw 'Retained105 model was incorrectly listed for deletion.'}
    foreach($taskKeep in $taskProtected){
        if((Test-TaskUnder $taskPath $taskKeep) -and $taskCandidate.reason -notlike 'redundant deployment archive*'){throw ('Protected target: '+$taskPath)}
    }
    $taskInfo=Get-Item -LiteralPath $taskPath -Force
    if($taskInfo.PSIsContainer){throw 'Plan must contain files only.'}
    if($taskInfo.Length -ne $taskCandidate.bytes){throw ('Target size changed: '+$taskPath)}
    if([Math]::Abs($taskInfo.LastWriteTimeUtc.Ticks-[decimal]$taskCandidate.mtime_utc_ticks) -gt 20000000){throw ('Target modified after planning: '+$taskPath)}
    $taskWalk=$taskInfo
    while($taskWalk -and $taskWalk.FullName.Length -ge $taskParentRoot.Length){
        if(($taskWalk.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0){throw ('Reparse target/ancestor: '+$taskPath)}
        $taskWalk=if($taskWalk.PSIsContainer){$taskWalk.Parent}else{$taskWalk.Directory}
    }
}
foreach($taskModel in $taskPlan.retained_models){
    $taskInfo=Get-Item -LiteralPath $taskModel.path -Force
    if($taskInfo.Length -ne $taskModel.bytes){throw ('Protected model missing/changed: '+$taskModel.job)}
}

$taskLog=Join-Path $taskRoot 'deletion_journal.jsonl'
if(Test-Path -LiteralPath $taskLog){throw 'Existing journal found; no automatic replay.'}
$taskDeleted=0;$taskBytes=[long]0;$taskFailed=0
foreach($taskCandidate in $taskPlan.candidates){
    try {
        Remove-Item -LiteralPath $taskCandidate.path -Force -ErrorAction Stop
        if(Test-Path -LiteralPath $taskCandidate.path){throw 'Target still exists after deletion.'}
        $taskDeleted++;$taskBytes+=[long]$taskCandidate.bytes
        $taskRecord=@{path=$taskCandidate.path;bytes=$taskCandidate.bytes;status='DELETED';reason=$taskCandidate.reason;utc=[DateTime]::UtcNow.ToString('o')}
    } catch {
        $taskFailed++
        $taskRecord=@{path=$taskCandidate.path;bytes=$taskCandidate.bytes;status='FAILED_PRESERVED';error=$_.Exception.Message;utc=[DateTime]::UtcNow.ToString('o')}
    }
    $taskRecord | ConvertTo-Json -Compress | Add-Content -LiteralPath $taskLog -Encoding UTF8
    if((($taskDeleted+$taskFailed)%100) -eq 0){Write-Output ('Cleanup progress: '+$taskDeleted+' deleted; '+$taskFailed+' preserved failures')}
}
$taskReceipt=@{status=if($taskFailed -eq 0){'DELETION_COMPLETE_PENDING_POSTCHECK'}else{'PARTIAL_PENDING_POSTCHECK'};deleted_files=$taskDeleted;deleted_bytes=$taskBytes;failed_files=$taskFailed;plan_sha256=$taskActualHash;utc=[DateTime]::UtcNow.ToString('o');no_recursive_deletion=$true;current_event_inference_not_stopped=$true}
$taskReceipt | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $taskRoot 'deletion_receipt.json') -Encoding UTF8
$taskReceipt | ConvertTo-Json -Depth 6
