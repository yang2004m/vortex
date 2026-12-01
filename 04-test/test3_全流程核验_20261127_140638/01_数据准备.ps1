. (Join-Path $PSScriptRoot '审计运行库.ps1')
$DataRoot = Join-Path $Project 'data_last'
$Annotations = Join-Path $DataRoot 'images'
$Kb = Join-Path $Code 'auroral_knowledge_base\manual_shape_kb'
$Reviews = Join-Path $Audit 'reviews.jsonl'
$Split = Join-Path $Audit 'split.jsonl'
$Prepared = Join-Path $Audit 'prepared'
$Pending = Join-Path $Audit 'reviews_pending.jsonl'
$PortableData = Join-Path $Audit 'data_last_可直接训练'
$common = @('-B', $Entry, '--config', $Cfg)
Invoke-Stage -Id '00_precheck' -Arguments ($common + @('run','--check')) -Inputs @($Cfg,$Annotations,$Kb) -Outputs @($Cfg)
Invoke-Stage -Id '01_import_manual_labels' -Arguments ($common + @('import-manual-labels','--annotations',$Annotations,'--shape-kb',$Kb,'--seed','20261126','--out',$Reviews)) -Inputs @($Annotations,$Kb) -Outputs @($Reviews)
Invoke-Stage -Id '02_split_data' -Arguments ($common + @('split-data',$Reviews,'--night-proxy','--seed','42','--out',$Split)) -Inputs @($Reviews) -Outputs @($Split)
Invoke-Stage -Id '03_prepare_training' -Arguments ($common + @('prepare-training',$Split,'--include-test-embedding','--out',$Prepared)) -Inputs @($Split,$Cfg) -Outputs @((Join-Path $Prepared 'data_policy.json'),(Join-Path $Prepared 'train_embedding.jsonl'),(Join-Path $Prepared 'val_embedding.jsonl'),(Join-Path $Prepared 'test_embedding.jsonl'),(Join-Path $Prepared 'train_instruct.jsonl'),(Join-Path $Prepared 'val_instruct.jsonl'))
Invoke-Stage -Id '04_bootstrap_review' -Arguments ($common + @('bootstrap-review','--annotations',$Annotations,'--out',$Pending)) -Inputs @($Annotations) -Outputs @($Pending)
$Expand = Join-Path $DataRoot 'tools\prepare_training.py'
Invoke-Stage -Id '05_expand_data_last' -Arguments @('-B',$Expand,'--out',$PortableData) -Inputs @($Expand,(Join-Path $DataRoot 'split.jsonl'),(Join-Path $DataRoot 'reviews.jsonl'),(Join-Path $DataRoot 'embedding')) -Outputs @((Join-Path $PortableData 'split.jsonl'),(Join-Path $PortableData 'reviews.jsonl'),(Join-Path $PortableData 'embedding\train_embedding.jsonl'),(Join-Path $PortableData 'embedding\val_embedding.jsonl'),(Join-Path $PortableData 'embedding\test_embedding.jsonl'))
