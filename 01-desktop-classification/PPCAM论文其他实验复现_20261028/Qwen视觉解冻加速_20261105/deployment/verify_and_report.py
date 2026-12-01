from pathlib import Path
import tarfile,hashlib,json,datetime
ROOT=Path(__file__).resolve().parent.parent
folder=ROOT/'deployment/remote_evidence';archive=folder/'fast_v2_audit_20261105_2230.tar.gz'
expected='063316ffb926544cc54d588bad32d04d6b94e4230784be612e9cbf197011498a'
assert hashlib.sha256(archive.read_bytes()).hexdigest()==expected
out=folder/'verified_v2_20261105_2230';out.mkdir(exist_ok=False)
with tarfile.open(archive) as t:
    assert all(not Path(m.name).is_absolute() and '..' not in Path(m.name).parts and (m.isfile() or m.isdir()) for m in t.getmembers())
    t.extractall(out)
def read(p):return json.loads(p.read_text(encoding='utf-8'))
assert read(out/'v2/optimization_exit.json')['exit_code']==0
opt=read(out/'v2/run/optimization_receipt.json');assert opt['status']=='PASS' and opt['training_still_paused'] and opt['new_formal_updates']==0
assert read(out/'v2/run/input_integrity_receipt.json')['status']=='PASS'
summary=read(out/'v2/run/benchmark_summary.json');assert len(summary['candidates'])==9 and all(c['exit_code']==0 for c in summary['candidates'])
seal=read(out/'v2/fast_code_manifest.json');assert all(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==h for n,h in seal.items())
fixtures=[]
for p in (out/'v2/run/benchmark').glob('*/receipt.json'):
    r=read(p);assert r['status']=='PASS'
    for counts in (r['original_fixture_counts'],r['fast_fixture_counts']):
        assert counts['encoder_images_started']==counts['encoder_images_completed']
        assert counts['head_images_started']==counts['head_images_completed']
    fixtures.append(r)
updates=sum(r['original_fixture_counts']['discarded_optimizer_updates']+r['fast_fixture_counts']['discarded_optimizer_updates'] for r in fixtures)
assert updates==135
paused=read(out/'original/authorized_pause_20261105/worker_paused_receipt.json');assert paused['counts']['optimizer_updates']==1906
assert read(out/'original/run/U0_seed26/completion_receipt.json')['status']=='PASS'
assert read(out/'original/run/process_exits/U0_seed26.json')['exit_code']==0
chosen=[]
for mode,e in summary['execution_settings'].items():
    name=f"{mode}_micro{e['micro']}_gc{int(e['checkpoint'])}"
    r=read(out/'v2/run/benchmark'/name/'receipt.json')
    chosen.append(dict(mode=mode,micro=e['micro'],vision_micro=2,checkpoint=e['checkpoint'],source_original_seconds=r['original_source']['effective_update_seconds'],
        source_fast_seconds=r['fast_source']['effective_update_seconds'],source_speedup=r['source_speedup'],fast_adapt_seconds=r['fast_adapt']['effective_update_seconds'],
        original_source_peak_gib=r['original_source']['peak_allocated_bytes']/1024**3,fast_source_peak_gib=r['fast_source']['peak_allocated_bytes']/1024**3,
        projected_with_complete_cache_gib=r['projected_full_cache_vram_bytes']/1024**3,feature_relative_l2=r['parity']['feature_relative_l2'],gradient_relative_l2=r['parity']['gradient']['relative_l2']))
receipt=dict(status='OPTIMIZED_READY_PAUSED',remote_root='/root/autodl-tmp/qwen_unfreeze_fast_v2_20261105',
    original_formal_queue_paused=True,completed_reused=['U0_seed26'],paused_excluded_job='U1_seed26',paused_excluded_updates=1906,
    core_jobs=9,new_core_jobs=8,new_formal_updates_after_pause=0,auto_resume=False,selected=chosen,
    cpu_tests=2,gpu_candidates_pass=9,discarded_v2_optimizer_updates=updates,discarded_v1_optimizer_updates=15,
    v1_rejected_reason='Visual batch-size BF16 drift exceeded unchanged feature tolerance; all failure records preserved',
    numerical_trace_encoder_images=48,numerical_trace_optimizer_updates=0,evidence_sha256=expected,password_saved=False,automation_created=False)
(ROOT/'deployment/optimization_acceptance.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
lines=['# 暂停与提速验收报告','',
'正式训练仍暂停：U0_seed26已完成并复用；U1_seed26在source第20轮、1906次更新后保存partial.pt。暂停退出码和原始错误保留，不冒充成功。',
'', '后续范围为U0/U3/U6 × 种子26/27/28，共9次，其中8次尚未启动。不会继续原完整27次，也没有定时监控。','',
'## 短基准结果','',
'缓存热身后，对同一合成有效批量16的更新计时；不包含完整缓存填充、验证、全量输出和磁盘保存时间。各配置选取综合source/adapt吞吐最快且通过数值与显存检查的候选，不按定位或分类表现选择。','',
'|配置|任务头微批|原更新秒|加速更新秒|提速|短基准源阶段实测峰值GiB|完整缓存后预计峰值GiB|',
'|---|---:|---:|---:|---:|---:|---:|']
for r in chosen:lines.append(f"|{r['mode']}|{r['micro']}|{r['source_original_seconds']:.3f}|{r['source_fast_seconds']:.3f}|{r['source_speedup']:.2f}×|{r['fast_source_peak_gib']:.2f}|{r['projected_with_complete_cache_gib']:.2f}|")
lines +=['','完整缓存预计值与短基准实测值区分报告。U6无冻结前缀缓存，实测源阶段显存峰值约21.4GiB；原实现约6.47GiB。GPU占用随阶段变化，未声称全程固定利用率，也没有用无效分配占满显存。','',
'## 数值与完整性','',
'9个候选均PASS。选定三组的特征相对L2误差均为0；损失相对差约3.46e-8；梯度在预设BF16容差内，但不保证逐位一致。阈值未放宽。原输入和源码SHA再次核验PASS。','',
'第一版视觉微批直接增大，特征误差约0.038，超过0.005阈值，已拒绝。数值追踪48张次视觉前向、0优化，确认同批大小的注意力批量化结果一致。第二版保持视觉微批2，缓存对应形状的冻结前缀，将任务头微批扩大并集中反传。第一版15次技术优化更新全部丢弃；第二版135次技术优化更新全部丢弃。正式训练新增0次。','',
'## 保持不变与使用','',
'数据划分、抽样、合成20轮＋真实100轮、前2轮任务头热身、有效批量16/真实8＋回放8、损失和学习率不变。冻结与解冻仍是主要比较因素；复用的U0_seed26为旧执行方式，后续加速执行经过容差检查，报告明确标记。','',
'准备好后执行本目录run_all.ps1启动剩余8次；加-WatchOnly仅查看，保持暂停。参考[运行说明](运行说明.md)。远程原始权重和全部失败/退出/基准收据保留；本地审计包已经过SHA校验。']
(ROOT/'暂停与提速验收报告.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps(receipt,ensure_ascii=False))
