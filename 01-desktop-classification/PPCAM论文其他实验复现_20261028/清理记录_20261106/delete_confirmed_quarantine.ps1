param([switch]$Commit)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
$auditRoot=$PSScriptRoot
$planPath=Join-Path $auditRoot 'cleanup_plan.json'
$manifestPath=Join-Path $auditRoot 'quarantined_files.csv'
$receiptPath=Join-Path $auditRoot 'permanent_deletion_receipt.json'
$journalPath=Join-Path $auditRoot 'permanent_deletion_journal.jsonl'
if(Test-Path -LiteralPath $receiptPath){throw 'Deletion receipt already exists; inspect history instead of replaying.'}
if(Test-Path -LiteralPath $journalPath){throw 'Deletion journal already exists; inspect history instead of replaying.'}
$planHash=(Get-FileHash -LiteralPath $planPath -Algorithm SHA256).Hash.ToLowerInvariant()
if($planHash -ne 'f61addb0e9d24abcec61355df0c1f6bfe1ea9ed264d70f3dc59d7c4d39afdcea'){throw 'Original reviewed plan changed.'}
$plan=Get-Content -LiteralPath $planPath -Raw -Encoding UTF8 | ConvertFrom-Json
$rows=@(Import-Csv -LiteralPath $manifestPath -Encoding UTF8)
if($rows.Count -ne 876 -or @($plan.candidates).Count -ne 876){throw 'Unexpected deletion count.'}
$bases=@{
 C='C:\Users\DeepLearningGroup\Desktop\classification'
 D='D:\Aurora_Cloud_Backup_20261106'
}
$qroots=@{}
foreach($volume in @('C','D')){$qroots[$volume]=[IO.Path]::GetFullPath((Join-Path $bases[$volume] '_obsolete_quarantine_20261106')).TrimEnd('\')}
$candidateMap=@{}
foreach($r in $plan.candidates){$candidateMap[[IO.Path]::GetFullPath($r.path)]=$r}
$seen=@{}
$totalBytes=[long]0
function Assert-OrdinaryPath([string]$path,[string]$boundary){
 $p=[IO.Path]::GetFullPath($path)
 if(-not ($p.Equals($boundary,[StringComparison]::OrdinalIgnoreCase) -or $p.StartsWith($boundary+'\',[StringComparison]::OrdinalIgnoreCase))){throw ('Out-of-bound target: '+$p)}
 while($true){
  $item=Get-Item -LiteralPath $p -Force -ErrorAction Stop
  if(($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0){throw ('Reparse point rejected: '+$p)}
  if($p.Equals($boundary,[StringComparison]::OrdinalIgnoreCase)){break}
  $p=[IO.Path]::GetDirectoryName($p)
 }
}
foreach($r in $rows){
 if(-not $bases.ContainsKey($r.volume) -or $r.status -ne 'MOVED_RECOVERABLE'){throw 'Unexpected manifest row.'}
 $source=[IO.Path]::GetFullPath($r.source)
 $dest=[IO.Path]::GetFullPath($r.destination)
 $base=$bases[$r.volume];$boundary=$qroots[$r.volume]
 if(-not $source.StartsWith($base+'\',[StringComparison]::OrdinalIgnoreCase)){throw 'Original source out of scope.'}
 $expected=Join-Path $boundary $source.Substring($base.Length+1)
 if(-not $dest.Equals($expected,[StringComparison]::OrdinalIgnoreCase)){throw 'Quarantine path does not match reviewed source.'}
 if($seen.ContainsKey($dest)){throw 'Duplicate deletion path.'};$seen[$dest]=$true
 if(-not $candidateMap.ContainsKey($source)){throw 'Deletion absent from reviewed plan.'}
 $candidate=$candidateMap[$source]
 $item=Get-Item -LiteralPath $dest -Force
 if($item.PSIsContainer -or $item.Length -ne [long]$r.bytes -or $item.Length -ne [long]$candidate.bytes){throw ('Quarantined file changed: '+$dest)}
 # The old tick field was calculated through a Python float and can round by
 # 100ns. Compare the original exact integer nanosecond field instead.
 $actualNs=([decimal]$item.LastWriteTimeUtc.Ticks-[decimal]621355968000000000)*100
 if($actualNs -ne [decimal]$candidate.mtime_ns){throw ('Quarantined timestamp changed: '+$dest)}
 Assert-OrdinaryPath $dest $boundary
 $totalBytes+=$item.Length
}
if($totalBytes -ne 92972492179){throw 'Deletion bytes differ from reviewed plan.'}
foreach($volume in @('C','D')){
 Assert-OrdinaryPath $qroots[$volume] $bases[$volume]
 $actual=@(Get-ChildItem -LiteralPath $qroots[$volume] -Recurse -File -Force)
 foreach($item in $actual){if(-not $seen.ContainsKey($item.FullName)){throw ('Unlisted quarantine file: '+$item.FullName)}}
 $expectedCount=@($rows | Where-Object volume -eq $volume).Count
 if($actual.Count -ne $expectedCount){throw 'Quarantine inventory differs.'}
}
$related=Get-Content -LiteralPath (Join-Path $auditRoot 'retained_related_source_stage_weights.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$protected=@($plan.retained_models)+@($related)
if($protected.Count -ne 207){throw 'Protected models must contain 105 final and 102 source-stage weights.'}
function Verify-Protected([string]$phase){
 $i=0
 foreach($r in $protected){
  $p=[IO.Path]::GetFullPath($r.path)
  foreach($boundary in $qroots.Values){if($p.StartsWith($boundary+'\',[StringComparison]::OrdinalIgnoreCase)){throw 'Protected model falls inside deletion roots.'}}
  $item=Get-Item -LiteralPath $p -Force
  if($item.Length -ne [long]$r.bytes -or (Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash.ToLowerInvariant() -ne $r.sha256){throw ('Protected model verification failed: '+$p)}
  $i++;if($i%25 -eq 0){Write-Output ($phase+' model SHA verified '+$i+'/207')}
 }
}
Verify-Protected 'Before deletion'
Write-Output ('Verified deletion targets: '+$rows.Count+' files, '+$totalBytes+' bytes. Protected models: 207.')
if(-not $Commit){Write-Output 'CHECK_ONLY: no files deleted.';exit 0}
$freeBefore=@{};foreach($volume in @('C','D')){$freeBefore[$volume]=([IO.DriveInfo]::new($volume+':\')).AvailableFreeSpace}
$deleted=0;$deletedBytes=[long]0;$failures=@();$started=[DateTime]::UtcNow.ToString('o')
foreach($r in $rows){
 try{
  $p=[IO.Path]::GetFullPath($r.destination)
  Assert-OrdinaryPath $p $qroots[$r.volume]
  if((Get-Item -LiteralPath $p -Force).Length -ne [long]$r.bytes){throw 'Target changed immediately before deletion.'}
  Remove-Item -LiteralPath $p -Force -ErrorAction Stop
  if(Test-Path -LiteralPath $p){throw 'File still exists after deletion.'}
  $entry=@{status='PERMANENTLY_DELETED';path=$p;bytes=[long]$r.bytes;volume=$r.volume;utc=[DateTime]::UtcNow.ToString('o')}
  $entry | ConvertTo-Json -Compress | Add-Content -LiteralPath $journalPath -Encoding UTF8
  $deleted++;$deletedBytes+=[long]$r.bytes
  if($deleted%100 -eq 0){Write-Output ('Permanently deleted '+$deleted+'/876')}
 }catch{
  $failure=@{status='DELETE_FAILED';path=$r.destination;error=$_.Exception.Message;utc=[DateTime]::UtcNow.ToString('o')}
  $failure | ConvertTo-Json -Compress | Add-Content -LiteralPath $journalPath -Encoding UTF8
  $failures+=,$failure;break
 }
}
$protectedResult='PASS'
try{Verify-Protected 'After deletion'}catch{$protectedResult=$_.Exception.Message}
$freeAfter=@{};foreach($volume in @('C','D')){$freeAfter[$volume]=([IO.DriveInfo]::new($volume+':\')).AvailableFreeSpace}
$receipt=@{
 status=if($failures.Count -eq 0 -and $deleted -eq 876 -and $protectedResult -eq 'PASS'){'PASS'}else{'INCOMPLETE_REQUIRES_INSPECTION'}
 user_authorization='User explicitly requested permanent deletion of the previously quarantined files on 2026-11-06.'
 started_utc=$started;completed_utc=[DateTime]::UtcNow.ToString('o');plan_sha256=$planHash
 manifest_sha256=(Get-FileHash -LiteralPath $manifestPath -Algorithm SHA256).Hash.ToLowerInvariant()
 permanently_deleted_files=$deleted;permanently_deleted_bytes=$deletedBytes
 protected_final_models=105;protected_source_stage_weights=102;protected_model_sha256_before_after=$protectedResult
 quarantine_roots=$qroots;free_bytes_before=$freeBefore;free_bytes_after=$freeAfter
 failures=$failures;remote_mutations=0;new_inference_forwards=0;new_optimizer_updates=0
}
$receipt | ConvertTo-Json -Depth 7 | Set-Content -LiteralPath $receiptPath -Encoding UTF8
$receipt | ConvertTo-Json -Depth 7
if($receipt.status -ne 'PASS'){throw 'Deletion did not complete cleanly; receipt and history preserved. No automatic retry.'}
