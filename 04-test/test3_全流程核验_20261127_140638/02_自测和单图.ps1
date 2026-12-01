. (Join-Path $PSScriptRoot '审计运行库.ps1')
$common = @('-B', $Entry, '--config', $DetectCfg)
$Image = Join-Path $Project 'data_last\images\c_N20031219G033143_be2a35c65d99\original.jpg'
$Result = Join-Path $Audit 'detect_one'
$Selftest = Join-Path $Audit 'isolated_self_test.py'
Invoke-Stage -Id '06_self_test' -Arguments @('-B',$Selftest) -Inputs @($Selftest,(Join-Path $Code 'aurora_qwen\config.toml')) -Outputs @((Join-Path $Audit 'self_test_passed.txt'))
Invoke-Stage -Id '07_detect_one' -Arguments ($common + @('detect',$Image,'--out',$Result)) -Inputs @($Image,$DetectCfg,(Join-Path $Code 'auroral_knowledge_base'),(Join-Path $Code 'Qwen_Model_Kit\models'),(Join-Path $Code 'aurora_pilot\models')) -Outputs @((Join-Path $Result '00_manifest.json'),(Join-Path $Result '01_windows.json'),(Join-Path $Result '02_localization'),(Join-Path $Result '03_candidates.json'),(Join-Path $Result '05_result.json'),(Join-Path $Result 'overlay.png'))
