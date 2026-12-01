. (Join-Path $PSScriptRoot '审计运行库.ps1')
function Wait-RecordedStage([string]$Id, [bool]$Required = $true) {
    $file = Join-Path $Logs "$Id.json"
    $until = (Get-Date).AddMinutes(35)
    while ((Get-Date) -lt $until) {
        if (Test-Path -LiteralPath $file) {
            try { $state = Get-Content -LiteralPath $file -Raw -Encoding UTF8 | ConvertFrom-Json } catch { $state = $null }
            if ($state.status -eq 'passed') { return }
            if ($state.status -eq 'failed') {
                if ($Required) { throw "Required stage failed: $Id" }
                return
            }
        }
        Start-Sleep -Seconds 2
    }
    throw "Timed out waiting for stage: $Id"
}
Wait-RecordedStage '03_prepare_training'
$Fixtures = Join-Path $Audit 'fixtures'
$Prep = Join-Path $Audit 'prepared'
$Split = Join-Path $Audit 'split.jsonl'
$Helper = Join-Path $Audit 'select_smoke_inputs.py'
$Train = Join-Path $Fixtures 'train_embedding.jsonl'
$Val = Join-Path $Fixtures 'val_embedding.jsonl'
$InstructTrain = Join-Path $Fixtures 'train_instruct.jsonl'
$BatchSplit = Join-Path $Fixtures 'batch_split.jsonl'
Invoke-Stage -Id '08_select_smoke_inputs' -Arguments @('-B',$Helper) -Inputs @($Helper,$Split,(Join-Path $Prep 'train_embedding.jsonl'),(Join-Path $Prep 'val_embedding.jsonl'),(Join-Path $Prep 'train_instruct.jsonl')) -Outputs @($Train,$Val,$InstructTrain,$BatchSplit,(Join-Path $Fixtures 'summary.json'))
Wait-RecordedStage '06_self_test' $false
if ((Get-Content -LiteralPath (Join-Path $Logs '06_self_test.json') -Raw -Encoding UTF8 | ConvertFrom-Json).status -eq 'passed') {
    Wait-RecordedStage '07_detect_one' $false
}
$common = @('-B',$Entry,'--config',$Cfg)
$detect = @('-B',$Entry,'--config',$DetectCfg)
$EmbeddingBase = Join-Path $Code 'Qwen_Model_Kit\models\Qwen3-VL-Embedding-2B'
$InstructBase = Join-Path $Code 'Qwen_Model_Kit\models\Qwen3-VL-4B'
$DinoBase = Join-Path $Code 'aurora_pilot\models\grounding-dino-tiny-a2bb814d'
$Knowledge = Join-Path $Code 'auroral_knowledge_base'
$Embedding = Join-Path $Audit 'embedding'
$Resumed = Join-Path $Audit 'embedding_resumed'
$EmbeddingAdapter = Join-Path $Resumed 'adapter'
$Instruct = Join-Path $Audit 'instruct'
$InstructAdapter = Join-Path $Instruct 'adapter'
$ProjectionDir = Join-Path $Audit 'projection'
$Projection = Join-Path $ProjectionDir 'projection.npz'
$Retrieval = Join-Path $Audit 'retrieval_val_smoke.json'
$Batch = Join-Path $Audit 'batch_test'
$Localization = Join-Path $Audit 'localization_test_smoke.json'
$Queued = Join-Path $Audit 'reviews_queued.jsonl'
Invoke-Stage -Id '09_train_embedding' -Arguments ($common + @('train-embedding',$Train,'--out',$Embedding,'--epochs','1','--rank','4','--grad-accum','2','--max-steps','1','--seed','42')) -Inputs @($Train,$Cfg,$EmbeddingBase) -Outputs @((Join-Path $Embedding 'adapter\adapter_model.safetensors'),(Join-Path $Embedding 'checkpoint.json'),(Join-Path $Embedding 'loss.jsonl'),(Join-Path $Embedding 'checkpoints\step-00000001\training_state.pt'))
Invoke-Stage -Id '10_resume_embedding' -Arguments ($common + @('train-embedding',$Train,'--out',$Resumed,'--epochs','1','--rank','4','--grad-accum','2','--max-steps','2','--seed','42','--resume-from',$Embedding)) -Inputs @($Train,$Cfg,$EmbeddingBase,(Join-Path $Embedding 'checkpoints\step-00000001')) -Outputs @((Join-Path $EmbeddingAdapter 'adapter_model.safetensors'),(Join-Path $Resumed 'checkpoint.json'),(Join-Path $Resumed 'loss.jsonl'),(Join-Path $Resumed 'checkpoints\step-00000002\training_state.pt'))
Invoke-Stage -Id '11_train_instruct' -Arguments ($common + @('train-instruct',$InstructTrain,'--out',$Instruct,'--epochs','1','--rank','4','--grad-accum','2','--micro-batch-size','1','--max-steps','1','--seed','42')) -Inputs @($InstructTrain,$Cfg,$InstructBase) -Outputs @((Join-Path $InstructAdapter 'adapter_model.safetensors'),(Join-Path $Instruct 'checkpoint.json'),(Join-Path $Instruct 'loss.jsonl'))
Invoke-Stage -Id '12_train_projection' -Arguments ($common + @('train-projection',$Train,'--out',$ProjectionDir,'--embedding-adapter',$EmbeddingAdapter,'--epochs','1','--rank','4','--max-steps','1','--seed','42')) -Inputs @($Train,$Cfg,$EmbeddingBase,$EmbeddingAdapter) -Outputs @($Projection,(Join-Path $ProjectionDir 'checkpoint.json'),(Join-Path $ProjectionDir 'loss.jsonl'))
Invoke-Stage -Id '13_evaluate_retrieval' -Arguments ($common + @('evaluate-retrieval',$Val,'--out',$Retrieval,'--embedding-adapter',$EmbeddingAdapter,'--projection',$Projection)) -Inputs @($Val,$Cfg,$EmbeddingBase,$EmbeddingAdapter,$Projection) -Outputs @($Retrieval)
Invoke-Stage -Id '14_detect_batch' -Arguments ($detect + @('detect-batch',$BatchSplit,'--split','test','--out',$Batch,'--embedding-adapter',$EmbeddingAdapter,'--instruct-adapter',$InstructAdapter,'--projection',$Projection)) -Inputs @($BatchSplit,$DetectCfg,$Knowledge,$EmbeddingBase,$InstructBase,$DinoBase,$EmbeddingAdapter,$InstructAdapter,$Projection) -Outputs @((Join-Path $Batch 'batch.json'))
Invoke-Stage -Id '15_evaluate_localization' -Arguments ($detect + @('evaluate',$BatchSplit,$Batch,'--split','test','--top-k','8','--out',$Localization)) -Inputs @($BatchSplit,$Batch) -Outputs @($Localization)
Invoke-Stage -Id '16_queue_candidates' -Arguments ($detect + @('queue-candidates',$BatchSplit,$Batch,'--top-k','8','--out',$Queued)) -Inputs @($BatchSplit,$Batch) -Outputs @($Queued)
