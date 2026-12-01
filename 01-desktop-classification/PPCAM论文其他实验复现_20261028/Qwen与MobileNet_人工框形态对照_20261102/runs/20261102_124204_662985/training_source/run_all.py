"""One-command driver: preflight -> tests -> data -> two serial arms -> report."""
from pathlib import Path
from datetime import datetime
import argparse
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
from contextlib import contextmanager
from common import ROOT, read, write, sha, append, utc, source_binding, validate_config, Budget

def command(args,log_path):
    # Inherit live output and preserve each child output without a background detached GPU worker.
    with open(log_path,'w',encoding='utf-8') as log:
        p=subprocess.Popen(args,cwd=str(ROOT),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
            text=True,encoding='utf-8',errors='replace',bufsize=1)
        try:
            for line in p.stdout:
                print(line,end='',flush=True)
                log.write(line)
                log.flush()
            code=p.wait()
        except BaseException:
            if p.poll() is None:
                p.terminate()
                try: p.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    p.kill(); p.wait(timeout=10)
            raise
    if code:
        raise RuntimeError(f'Child exited with {code}; preserved log: {log_path}')

def report(run,c):
    rows=[read(run/a/'summary.json') for a in ['mobilenet','qwen']]
    import csv
    with (run/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['model','updates','validation_localization_F1','test_localization_F1','precision','recall','TP','FP','FN','score_threshold'])
        for r in rows:
            t=r['test']
            writer.writerow([r['arm'],r['updates'],r['best_validation']['f1'],t['f1'],t['precision'],t['recall'],t['tp'],t['fp'],t['fn'],t['score_threshold']])
    lines=['# 合成形态定位可行性对照结果','',
        '这是独立合成几何的单实例定位试验，不是实际极光定位F1，也未运行真实极光弱监督适配或完整两层教师学生。',
        '', '| 模型 | 有效定位头更新 | 验证定位F1 | 留出合成集定位F1 | Precision | Recall |',
        '|---|---:|---:|---:|---:|---:|']
    for r in rows:
        t=r['test']
        lines.append(f"| {r['arm']} | {r['updates']} | {r['best_validation']['f1']:.4f} | {t['f1']:.4f} | {t['precision']:.4f} | {t['recall']:.4f} |")
    lines+=['','主指标：连续原图xyxy、IoU≥0.5、一对一匹配的实例定位F1；空图和空预测计入。分类F1没有替代定位F1。',
        '阈值和权重只由验证集确定，测试集在训练结束后计算一次。各组内渲染共享同一几何，不能当作独立几何样本。',
        '两个预训练来源不同、视觉容量不同，输入投影参数量不同；共同定位头结构、训练样本和随机采样预算一致，不能单凭此对照归因于模型规模或跨模态学习。',
        '这里只训练新增定位头，两个视觉编码器冻结；Qwen语言模型未加载，不生成理由。',
        '',f"课程模式：{'固定预算扩容，对照各阶段相同更新数；门槛仅记录，不声称过关' if c['advance_when_budget_exhausted'] else '严格门槛，未过关停止扩容；若更新数不同，不作等预算因果比较'}。",
        '保留 bright/dim、S/spiral、difficulty、空图等分组指标于各模型test_metrics.json。',
        '主要误差需看test_gallery.png与test_predictions.json；小样本或冒烟试验不支持论文性能结论。',
        '', '## 文件', '', '- comparison.csv：结果对照表',
        '- mobilenet、qwen：原始预测、指标、训练曲线数据、框图册、特征与源绑定、最佳及最后检查点',
        '- dataset/manifest.json：几何来源、完整程序框、划分和逐图SHA',
        '- journal.jsonl：真实前向与定位头优化分别记录',
        '', '无实际人工完整框评估集，因此没有真实极光定位F1。未加载旧PPCAM/Qwen实验权重，不恢复旧训练。']
    (run/'结果说明.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    import html
    html_rows=[]
    for r in rows:
        t=r['test']
        html_rows.append(f"<tr><td>{r['arm']}</td><td>{r['updates']}</td><td>{t['f1']:.4f}</td><td>{t['precision']:.4f}</td><td>{t['recall']:.4f}</td></tr>")
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>合成定位对照结果</title>
<style>body{max-width:1100px;margin:35px auto;padding:20px;font:17px system-ui;background:#111820;color:#eee}table{border-collapse:collapse;width:100%}td,th{padding:12px;border-bottom:1px solid #445}img{width:100%;max-width:900px}a{color:#8de}pre{white-space:pre-wrap}</style>
<h1>合成形态定位对照</h1><p>仅代表程序合成的单实例定位；不是实际极光定位F1。绿色是真框，橙色是超过验证阈值的预测。</p>
<table><tr><th>模型</th><th>有效更新</th><th>定位F1</th><th>Precision</th><th>Recall</th></tr>'''+''.join(html_rows)+'''</table>
<h2>MobileNet</h2><img src="mobilenet/test_gallery.png"><h2>Qwen视觉编码器</h2><img src="qwen/test_gallery.png">
<p><a href="comparison.csv">下载表格</a> · <a href="结果说明.md">完整说明</a></p><details><summary>协议与边界</summary><pre>'''+html.escape('\n'.join(lines))+'''</pre></details></html>'''
    (run/'结果总览.html').write_text(page,encoding='utf-8')
    write(run/'completion_receipt.json',{'utc':utc(),'scope':c['scope'],'smoke_test':c.get('smoke_test',False),
        'arms':{r['arm']:{'updates':r['updates'],'test_f1':r['test']['f1']} for r in rows},
        'real_aurora_forwards':0,'real_aurora_optimization':0,'old_experiments_resumed':False,
        'result_files_sha256':{p.name:sha(p) for p in [run/'comparison.csv',run/'结果说明.md']}})

def execute():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke-test',action='store_true')
    parser.add_argument('--strict-gates',action='store_true')
    parser.add_argument('--model-path')
    args=parser.parse_args()
    c=read(ROOT/'config.json')
    if args.model_path: c['qwen_model_path']=str(Path(args.model_path).resolve())
    if args.strict_gates: c['advance_when_budget_exhausted']=False
    if args.smoke_test:
        c.update(train_groups=4,validation_groups=2,test_groups=2,curriculum_group_limits=[2,4],
            steps_per_stage=4,validation_interval=4,batch_size=4,max_hours=.75,smoke_test=True)
    validate_config(c)
    if shutil.disk_usage(ROOT).free<c['min_disk_free_gib']*1024**3:
        raise RuntimeError('Less than configured free disk; nothing started')
    run=ROOT/'runs'/datetime.now().strftime(('%Y%m%d_%H%M%S_%f_smoke' if args.smoke_test else '%Y%m%d_%H%M%S_%f'))
    run.mkdir(parents=True,exist_ok=False)
    (run/'logs').mkdir()
    (run/'source').mkdir()
    os.environ.update(PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',TOKENIZERS_PARALLELISM='false',
        HF_HUB_OFFLINE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    print(f'RUN DIRECTORY: {run}',flush=True)
    write(run/'run_receipt.json',{'utc':utc(),'started_unix':time.time(),'python':sys.executable,
        'platform':platform.platform(),'pid':os.getpid(),'source_binding':source_binding()})
    write(run/'resolved_config.json',c)
    for p in list(ROOT.glob('*.py'))+list(ROOT.glob('*.ps1'))+[ROOT/'config.json']:
        shutil.copy2(p,run/'source'/p.name)
    write(ROOT/'latest_run.json',{'run':str(run),'started_utc':utc()})
    try:
        import torch
        import torchvision
        import transformers
        import safetensors
        if not torch.cuda.is_available(): raise RuntimeError('CUDA not available')
        free,total=torch.cuda.mem_get_info()
        if free<2*1024**3: raise RuntimeError('Less than 2 GiB currently free GPU memory; no worker launched')
        model_path=Path(c['qwen_model_path'])
        config=read(model_path/'config.json')
        if config['model_type'] not in ['qwen3_vl','qwen3_5']: raise RuntimeError('Unsupported local Qwen model')
        write(run/'environment.json',{'torch':torch.__version__,'torchvision':torchvision.__version__,
            'transformers':transformers.__version__,'safetensors':safetensors.__version__,
            'gpu':torch.cuda.get_device_name(0),'gpu_total_bytes':total,'gpu_free_at_start':free,
            'model_config':config,'model_config_sha256':sha(model_path/'config.json')})
        from data import prepare, HELPER
        shutil.copy2(HELPER,run/'source'/HELPER.name)
        command([sys.executable,'-B',str(ROOT/'selftest.py')],run/'logs/selftest.log')
        prepare(run,c)
        # Parent releases CUDA context allocations; model-bearing arms run serially and are awaited.
        for arm in ['mobilenet','qwen']:
            Budget(run,c).check(force=True)
            append(run/'journal.jsonl',{'event':'arm_start','arm':arm})
            command([sys.executable,'-B',str(ROOT/'experiment.py'),'--run',str(run),'--arm',arm],run/'logs'/f'{arm}.log')
        report(run,c)
        print(f'COMPLETED. Results: {run / "结果说明.md"}',flush=True)
    except BaseException as exc:
        write(run/'failure.json',{'utc':utc(),'exception_type':type(exc).__name__,'message':str(exc),
            'traceback':traceback.format_exc(),'automatic_replay':False,'run':str(run)})
        print(f'STOPPED. Evidence preserved: {run}',flush=True)
        raise

@contextmanager
def single_run_lock():
    lock=ROOT/'active_run.lock'
    try:
        fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError(f'Another run owns {lock}. Do not launch a second GPU run. If a previous process was killed, verify it exited before manually removing this exact lock file.')
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as f:
            json.dump({'pid':os.getpid(),'utc':utc(),'python':sys.executable},f)
            f.flush(); os.fsync(f.fileno())
        yield
    finally:
        # Every model-bearing child is awaited or terminated in command() before releasing the lock.
        lock.unlink()

def main():
    with single_run_lock():
        execute()

if __name__=='__main__':
    main()
