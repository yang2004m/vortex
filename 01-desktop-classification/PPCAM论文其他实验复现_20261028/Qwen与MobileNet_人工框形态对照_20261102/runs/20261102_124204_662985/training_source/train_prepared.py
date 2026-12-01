"""Serial bounded comparison on the exact user-approved prepared dataset, then real preview."""
from pathlib import Path
import argparse,os,sys,time,subprocess,shutil,traceback,json,csv,html,platform
from common import ROOT,read,write,sha,append,utc,source_binding,validate_config,Budget
from run_all import single_run_lock

def command(args,run,name):
    path=run/'logs'/f'{name}.log'
    assert not path.exists(),'never overwrite an existing formal worker log'
    with path.open('w',encoding='utf-8') as log:
        p=subprocess.Popen(args,cwd=str(ROOT),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',bufsize=1)
        append(run/'journal.jsonl',{'event':'worker_start','name':name,'pid':p.pid,'parent_pid':os.getpid()})
        try:
            for line in p.stdout:print(line,end='',flush=True);log.write(line);log.flush()
            code=p.wait()
        except BaseException:
            if p.poll() is None:
                p.terminate()
                try:p.wait(timeout=20)
                except subprocess.TimeoutExpired:p.kill();p.wait(timeout=10)
            write(run/f'{name}_process_exit.json',{'utc':utc(),'pid':p.pid,'exit_code':p.returncode,'interrupted':True})
            raise
    write(run/f'{name}_process_exit.json',{'utc':utc(),'pid':p.pid,'exit_code':code})
    append(run/'journal.jsonl',{'event':'worker_exit','name':name,'pid':p.pid,'exit_code':code})
    if code:raise RuntimeError(f'{name} exited {code}; source and counts retained, no automatic replay')

def prepare_real(run):
    previous=ROOT.parent/'Qwen轻量形态定位_一键实验_20261102/real_previews/20261102_105028'
    source=read(previous/'selection_manifest.json');out=run/'real_preview';out.mkdir(exist_ok=False)
    for name in ['inputs','images','source','source_reviews']:(out/name).mkdir()
    for r in source['records']:
        p=previous/r['input_copy'];assert sha(p)==r['sha256']
        shutil.copy2(p,out/r['input_copy'])
        old=previous/'source_reviews'/f"{r['id']}.json"
        if old.exists():shutil.copy2(old,out/'source_reviews'/old.name)
    parents={g['parent_group_id'] for g in read(run/'dataset/manifest.json')['groups']}
    source.update(model_run=str(run),selection_reused_from=str(previous),source_selection_sha256=sha(previous/'selection_manifest.json'),
        frozen_before_new_training=True,exposure_role='previously displayed development set; some reference-derived design exposure may exist; never blind-test claim')
    for r in source['records']:r['matches_new_synthesis_parent']=r['id'] in parents
    write(out/'selection_manifest.json',source)
    return out

def report(run,c):
    summaries={a:read(run/a/'summary.json') for a in ['mobilenet','qwen']}
    assert {s['updates'] for s in summaries.values()}=={900}
    assert len({s['sample_order_sha256'] for s in summaries.values()})==1
    assert len({s['shared_initial_head_sha256'] for s in summaries.values()})==1
    for a in summaries:assert read(run/f'{a}_process_exit.json')['exit_code']==0
    counts={a:read(run/a/'feature_receipt.json')['forward_images'] for a in summaries};assert set(counts.values())=={2304}
    with (run/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['model','updates','selected_update','validation_localization_F1','test_localization_F1','precision','recall','TP','FP','FN','score_threshold','frozen_encoder_image_forwards'])
        for a,s in summaries.items():
            t=s['test'];ck=read(run/a/'head_initialization_receipt.json')
            bestlog=[json.loads(line) for line in (run/'journal.jsonl').read_text(encoding='utf-8').splitlines() if line]
            best_update=next(r['update'] for r in bestlog if r.get('event')=='validation' and r.get('arm')==a and r['localization_f1']==s['best_validation']['f1'])
            w.writerow([a,s['updates'],best_update,s['best_validation']['f1'],t['f1'],t['precision'],t['recall'],t['tp'],t['fp'],t['fn'],t['score_threshold'],counts[a]])
    lines=['# 人工参考衍生合成数据：Qwen与MobileNet定位对照','',
        '使用用户已查看并认可的2304张440×440合成图；1536训练、384验证、384测试。384个几何变体来自5个真实设计参考，按参考父图严格分开：训练原序1/6/19、验证3、测试7。测试仍属已展示的开发留出集，不是独立真实事件测试。','',
        '| 视觉编码器 | 定位头更新 | 验证定位F1 | 合成留出定位F1 | Precision | Recall | 阈值 |','|---|---:|---:|---:|---:|---:|---:|']
    for a,s in summaries.items():
        t=s['test'];lines.append(f"| {a} | {s['updates']} | {s['best_validation']['f1']:.4f} | {t['f1']:.4f} | {t['precision']:.4f} | {t['recall']:.4f} | {t['score_threshold']} |")
    lines+=['','两个编码器冻结，输入448×448；共同定位头结构及其初始权重一致，输入投影因通道数不同。批量16、AdamW 0.001、每阶段300次更新，训练池32→128→256个组；记录两组实际抽样序列并核验SHA一致。预训练来源和容量不同，不能将差异单独归因为跨模态机制。',
        '门槛0.75仅作记录；按既定预算扩容，未达到不能称为过关。权重与阈值仅由验证集选出，测试结束后不回调参数。',
        '定位F1使用连续原图xyxy、IoU≥0.5、一对一匹配，计入空输出和程序无目标图。框是指定局部折返范围；负样本由局部平滑桥替换，有可能残留歧义轮廓。该指标只反映本程序标注任务，不能当作真实物理涡旋F1。',
        '固定20张真实图仅作全图冻结推理展示，阈值沿用各自合成验证选择；保留无框、最高候选和统一0—1响应图。没有真实域优化，不计算存在漏标疑虑的真实定位F1。',
        '本轮没有恢复旧实验、没有加载旧定位头适配器。CPU自检的1次合成优化另记，不计入两组正式900次。','',
        '所有384张合成测试图的预测保存在两组test_predictions.json；真实20张完整图册在real_preview/真实极光20张核查.html。']
    (run/'结果说明.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    table=''.join(f"<tr><td>{a}</td><td>{s['updates']}</td><td>{s['test']['f1']:.4f}</td><td>{s['test']['precision']:.4f}</td><td>{s['test']['recall']:.4f}</td></tr>" for a,s in summaries.items())
    page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><style>body{background:#111820;color:#eee;font:17px system-ui;max-width:1100px;margin:30px auto;padding:20px}td,th{padding:12px}img{max-width:100%}a{color:#9df}pre{white-space:pre-wrap;line-height:1.7}</style><h1>人工参考衍生合成定位对照</h1><p>以下是程序标注的合成定位F1；真实迁移请逐图查看。</p><table><tr><th>编码器</th><th>正式更新</th><th>合成定位F1</th><th>Precision</th><th>Recall</th></tr>'+table+'</table><p><a href="real_preview/真实极光20张核查.html">查看全部20张真实迁移</a> · <a href="全部新合成图.html">全部2304张输入</a> · <a href="comparison.csv">结果表</a></p><h2>MobileNet合成测试预览</h2><img src="mobilenet/test_gallery.png"><h2>Qwen合成测试预览</h2><img src="qwen/test_gallery.png"><details><summary>完整说明</summary><pre>'+html.escape('\n'.join(lines))+'</pre></details></html>'
    (run/'结果总览.html').write_text(page,encoding='utf-8')
    real=read(run/'real_preview/completion_receipt.json')
    write(run/'completion_receipt.json',{'utc':utc(),'arms':{a:{'updates':s['updates'],'synthetic_test_f1':s['test']['f1'],'encoder_synthetic_forwards':counts[a]} for a,s in summaries.items()},
        'sample_order_same':True,'common_head_initial_weights_same':True,'real_frozen_forwards_per_arm':20,'real_optimization':0,
        'real_localization_f1_computed':False,'cpu_selftest_fixture_updates':1,'old_experiments_resumed':False,
        'result_sha256':{p.name:sha(p) for p in [run/'comparison.csv',run/'结果说明.md']},'real_preview_receipt_sha256':sha(run/'real_preview/completion_receipt.json')})

def execute(run):
    c=read(run/'resolved_config.json');validate_config(c)
    ready=read(run/'dataset_ready_receipt.json');assert ready['images']==2304 and ready['manifest_sha256']==sha(run/'dataset/manifest.json')
    assert (run/'postprocess_repair_receipt.json').exists()
    assert not any((run/a).exists() for a in ['mobilenet','qwen']) and not (run/'training_launch_receipt.json').exists()
    assert not (ROOT/'data_prepare.lock').exists()
    Budget(run,c).check(force=True)
    source=run/'training_source';source.mkdir(exist_ok=False)
    for p in list(ROOT.glob('*.py'))+list(ROOT.glob('*.ps1'))+[ROOT/'config.json']:shutil.copy2(p,source/p.name)
    shutil.copytree(ROOT/'generator',source/'generator')
    binding=source_binding()
    real=prepare_real(run)
    write(run/'training_launch_receipt.json',{'utc':utc(),'pid':os.getpid(),'python':sys.executable,'dataset_manifest_sha256':ready['manifest_sha256'],
        'source_binding':binding,'budget_anchor_started_unix':read(run/'run_receipt.json')['started_unix'],'formal_updates_planned_per_arm':900,
        'cpu_postprocess_failure_preserved_and_sealed':True,'real_fixed_selection_sha256':sha(real/'selection_manifest.json')})
    os.environ.update(PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    import torch,torchvision,transformers,safetensors
    assert torch.cuda.is_available();free,total=torch.cuda.mem_get_info();assert free>=2*1024**3
    write(run/'environment.json',{'python':sys.executable,'platform':platform.platform(),'torch':torch.__version__,'torchvision':torchvision.__version__,
        'transformers':transformers.__version__,'gpu':torch.cuda.get_device_name(0),'free_gpu_bytes':free,'total_gpu_bytes':total,'safetensors':safetensors.__version__})
    command([sys.executable,'-B',str(ROOT/'selftest.py')],run,'cpu_selftest')
    for arm in ['mobilenet','qwen']:
        Budget(run,c).check(force=True)
        append(run/'journal.jsonl',{'event':'arm_start','arm':arm})
        command([sys.executable,'-B',str(ROOT/'experiment.py'),'--run',str(run),'--arm',arm],run,arm)
    command([sys.executable,'-B',str(ROOT/'real_inference_preview.py'),'--preview',str(real),'--managed-parent-pid',str(os.getpid())],run,'real_preview')
    assert source_binding()==binding,'bound source changed during execution'
    report(run,c)
    write(ROOT/'latest_run.json',{'run':str(run),'phase':'both formal arms and real preview complete'})
    print(f'COMPLETE: {run}',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--run');args=p.parse_args()
    run=Path(args.run) if args.run else Path(read(ROOT/'latest_run.json')['run'])
    with single_run_lock():
        code=1
        try:execute(run);code=0
        except BaseException as e:
            write(run/'training_failure.json',{'utc':utc(),'type':type(e).__name__,'message':str(e),'traceback':traceback.format_exc(),'automatic_replay':False});raise
        finally:write(run/'training_process_exit.json',{'utc':utc(),'pid':os.getpid(),'exit_code':code})
if __name__=='__main__':main()
