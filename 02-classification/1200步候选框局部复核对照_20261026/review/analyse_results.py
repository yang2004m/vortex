"""CPU-only paired analysis. This never alters the frozen inference or old labels."""
from pathlib import Path
import csv,json,hashlib,datetime
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def main():
    assert read(ROOT/'review/numeric_audit.json')['state']=='PASS'
    assert read(ROOT/'review/supervisor_exit.json')['exit_code']==0
    p=read(ROOT/'protocol.json');summary=read(ROOT/'results/summary.json')
    images=read(ROOT/'data/eval_inputs.json')['records'];date={r['id']:r['group_id'] for r in images}
    dates=sorted(set(date.values()));n=len(dates)
    weights=np.random.default_rng(26).multinomial(n,[1/n]*n,size=10000)
    with (ROOT/'results/per_image_metrics.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=[r for r in csv.DictReader(f) if r['policy']=='reject_only' and float(r['iou'])==.5]
    result=[]
    for arm in p['arms']:
        for cond,control in [('same_global','baseline'),('same_local','baseline'),('base_local','baseline'),('same_local','same_global')]:
            for group in ['all','single']:
                group_rows=[r for r in rows if r['arm']==arm and (group=='all' or r['group']=='single')]
                def counts(method):
                    return np.asarray([[sum(int(r[k]) for r in group_rows if r['condition']==method and date[r['id']]==d)
                                        for k in ['tp','fp','fn']] for d in dates],dtype=float)
                a,b=counts(cond),counts(control)
                def f1(c):
                    denom=2*c[...,0]+c[...,1]+c[...,2]
                    return np.divide(2*c[...,0],denom,out=np.full_like(denom,np.nan),where=denom>0)
                delta=f1(weights@a)-f1(weights@b)
                point=float(f1(a.sum(0))-f1(b.sum(0)))
                low,high=np.nanpercentile(delta,[2.5,97.5])
                result.append({'arm':arm,'condition':cond,'control':control,'group':group,'delta_F1':point,
                    'paired_date_bootstrap_95_low':float(low),'paired_date_bootstrap_95_high':float(high),
                    'date_groups':n,'bootstrap_resamples':10000,'seed':26,'valid_resamples':int(np.isfinite(delta).sum()),
                    'interpretation':'Exploratory uncertainty conditional on existing incomplete annotation; no annotation-error or seed uncertainty coverage.'})
    with (ROOT/'results/paired_comparisons.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(result[0]));w.writeheader();w.writerows(result)
    baseline=read(ROOT/'data/baseline.json')['records']
    old_seconds=sum(r['raw']['seconds'] for r in baseline)
    with (ROOT/'results/decisions.csv').open(encoding='utf-8-sig',newline='') as f:decisions=list(csv.DictReader(f))
    by_task={r['task_id']:r for r in decisions}
    latency={'old_cached_localization_seconds':old_seconds,'old_timing_is_historical_not_controlled_rerun':True,
             'new_unique_verifier_seconds':sum(float(r['seconds']) for r in by_task.values()),
             'unique_calls':len(by_task),'candidate_decisions':len(decisions),
             'exact_input_reuse':len(decisions)-len(by_task),'median_seconds_per_new_call':float(np.median([float(r['seconds']) for r in by_task.values()]))}
    lines=['# 复核收益、代价与解释','',
       '本轮没有后训练：复用三个正式1200步适配器和138份旧定位输出；测试不同观察方式与复核权重状态。',
       '只对原候选框筛选。未匹配原标注的框仍可能是真实漏标目标；以下变化是对旧参考标注的计分变化。',
       '', '|组别|方法|相对原结果全目标F1变化|已标注TP变化|计分FP变化|FN变化|支持/否定/不确定/无效|', '|---|---|---:|---:|---:|---:|---|']
    mainrows=[r for r in summary['metrics'] if r['iou']==.5 and r['policy']=='reject_only']
    for arm in p['arms']:
        base=next(r for r in mainrows if r['arm']==arm and r['condition']=='baseline')
        for r in [x for x in mainrows if x['arm']==arm and x['condition']!='baseline']:
            lines.append(f"|{arm}|{r['condition']}|{100*(r['f1']-base['f1']):+.2f}个百分点|{r['tp']-base['tp']:+d}|{r['fp']-base['fp']:+d}|{r['fn']-base['fn']:+d}|{r['support']}/{r['reject']}/{r['uncertain']}/{r['invalid']}|")
    lines+=['','裁剪的配对比较：same_local减same_global。两者同一个适配器、同一提示、两个448×448视图，区别是第二视图变成扩边局部。',
        '', '|组别|全目标F1差值|按日期配对重采样95%区间|', '|---|---:|---|']
    for r in result:
        if r['group']=='all' and r['control']=='same_global':lines.append(f"|{r['arm']}|{100*r['delta_F1']:+.2f}个百分点|[{100*r['paired_date_bootstrap_95_low']:+.2f}, {100*r['paired_date_bootstrap_95_high']:+.2f}]个百分点|")
    lines+=['','日期重采样仅反映这21个开发日期在当前参考标注下的抽样波动；不涵盖漏标、标注分歧、预训练暴露、模型种子或重复开发选择的偏差，不能作为独立测试显著性结论。',
        '判定支持不等于人工确认，格式无效而保留也不等于支持。若同模型大量不能输出指定分类格式，应报告任务格式迁移瓶颈，不能声称它已证实所有原框。',
        '原始Qwen关闭LoRA仍共享预训练骨干；其不同输出不是独立专家标签。主规则和support-only敏感性均保留，不按较高分选择规则。',
        '',f"真实新复核{latency['unique_calls']}次，精确相同输入复用{latency['exact_input_reuse']}次，对应{latency['candidate_decisions']}个候选判定；追加训练0。新复核生成耗时合计{latency['new_unique_verifier_seconds']:.1f}秒，中位每次{latency['median_seconds_per_new_call']:.2f}秒。旧定位历史耗时{old_seconds:.1f}秒只供来源参考，不是本轮受控测速。", 
        '不自动追加后训练。若未来需要训练复核器，必须先对训练区域的正例、易混淆负例和不确定样本做人工核实，不能把所有未标注区域当负例，也不能用本轮46图调优再冒称盲测。']
    (ROOT/'review/实证分析.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    save(ROOT/'review/paired_analysis_receipt.json',{'state':'PASS','time':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'source_summary_sha256':sha(ROOT/'results/summary.json'),'source_per_image_sha256':sha(ROOT/'results/per_image_metrics.csv'),
        'paired_csv_sha256':sha(ROOT/'results/paired_comparisons.csv'),'methods_reported_all':True,'date_groups':n,'latency':latency,
        'new_optimizer_updates':0,'new_model_calls':0,'reference_annotations_changed':False})
    print(json.dumps({'state':'PAIRED_ANALYSIS_PASS','date_groups':n,'rows':len(result)}),flush=True)

if __name__=='__main__':main()
