from pathlib import Path
import datetime,hashlib,json,csv

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def save(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def main():
    assert not (ROOT/'review/completion_receipt.json').exists()
    assert read(ROOT/'review/worker_exit.json')['exit_code']==0
    assert read(ROOT/'review/audit_exit.json')['exit_code']==0
    assert read(ROOT/'review/supervisor_exit.json')['exit_code']==0
    assert read(ROOT/'review/numeric_audit.json')['state']=='PASS'
    assert read(ROOT/'review/paired_analysis_receipt.json')['state']=='PASS'
    visual=read(ROOT/'review/visual_acceptance.json');assert visual['state']=='PASS' and visual['actual_browser_reading']
    binding=read(ROOT/'binding.json')
    for e in binding['files']:
        assert Path(e['path']).stat().st_size==e['bytes'] and sha(e['path'])==e['sha256'],e['path']
    s=read(ROOT/'results/summary.json');p=read(ROOT/'protocol.json');inf=read(ROOT/'results/inference_receipt.json')
    assert s['unique_new_generations']==412 and s['candidate_decisions_with_exact_input_reuse']==414
    assert s['new_training_updates']==0 and inf['new_optimizer_updates']==0
    old=read(Path(p['source_root'])/'review/completion_receipt.json')
    stamp=datetime.datetime.now(datetime.timezone.utc).isoformat()
    reproduction='''# 复现与真实计数

模型：Qwen/Qwen3-VL-4B-Instruct，原签名revision、本地NF4权重、语言q/v LoRA；三组正式1200状态与模型SHA由binding/data/checkpoints.json固定。实际恢复仅LoRA权重作推理，不创建优化器，不再训练。

来源：data/eval_inputs.json和eval_labels.json均为旧46张已使用开发图，data/baseline.json绑定旧138份原始回答。旧基线全部目标计分TP/FP/FN逐字复现为A 26/21/22、B 27/18/21、C 25/21/23。GT版本不变且可能漏标；不把未匹配框直接称为经专家确认的误报。

视图：每候选整图+重复整图，或整图+1.5倍扩边局部；两张448×448等比例视图，不创造细节。全部提示在protocol.json；双图输入实际tensor SHA、token数、固定生成参数、原始回答与token IDs均保留。每条独立输入只生成一次，JSON严格解析，不重问或追框。

正式运行：使用现有已绑定runtime执行code/supervise.py。其顺序为run.py→worker_exit→CPU audit.py→audit_exit/supervisor_exit。查看进度仅运行基础Python -B code/view_server.py --status（追加journal）；不用打开训练正在替换的状态文件。

分析：numeric_audit PASS后以同一runtime运行review/analyse_results.py；其为CPU表格核对和按日期配对bootstrap，不做模型调用。实际浏览7958预选病例、三组与全部4条件，记录visual_acceptance.json和截图，再运行review/finalize.py。

主计分固定strictIoU>.5、最高IoU一对一匹配；>.3/.7补充。单框F1、多框任意命中F1、全目标F1分开。主规则仅明确reject删框；support/uncertain/invalid/限时/截断保留。support-only仅敏感性分析，不能按最高分取代主规则。

来源1200历史：旧长程新增唯一3240次，实际3253次（13次恢复重放），更早三组120步合计360次复用。因此完整1200三组历史唯一3600、实际3613；来源预检合成优化另列，不混入本轮。本轮新优化0次、无训练样本暴露和训练重放。

本轮预检：20项CPU契约检查（含100次独立NumPy匹配核对）；三完整checkpoint 144键/优化器1200步/有限值；真实预检前向0，合成兼容前向2，预检生成0，合成优化0。冻结视觉重建匹配旧签名状态，推理终态无梯度、已使用的三组适配器及视觉权重不变。

本轮正式：412次唯一真实新生成，对应414次候选判定（精确重复输入复用2次）；旧定位原始回答138份严格复用，不重定位。stage1200固定，不选seed、阈值、提示或最高阶段。

复现边界：同作者本地核验，不是独立P2；实际读图仅4个预选病例，不是全46专家读图；单帧不能证明物理旋转。本轮沿用被多次开发使用且可能漏标的参考集，不是新盲测。结果不能直接作为模型发现真实漏标目标的独立证据。
'''
    (ROOT/'review/复现清单.md').write_text(reproduction,encoding='utf-8')
    save(ROOT/'review/work_status.json',{'state':'COMPLETE','time':stamp,'root':str(ROOT),'url':'http://127.0.0.1:7958/',
        'new_training_updates':0,'new_generations':412,'old_predictions_reused':138,'exact_input_reuse':2,
        'numeric_audit':'PASS','paired_analysis':'PASS','actual_visual_acceptance':'PASS',
        'remaining_required_work':[],'automatic_post_training':False,'old_automation_remains':'PAUSED'})
    save(ROOT/'review/milestones.json',{'startup_notice_sent':True,'first_base_all_support_interim_notice_sent':True,
        'all_inference_complete':True,'numeric_PASS':True,'visual_PASS':True,'final_delivery_ready':True,'time':stamp,
        'no_automatic_additional_training':True})
    excluded={'artifact_manifest.json','review/completion_receipt.json','review/completion_seal.json','review/work_status.json','review/milestones.json',
              'review/view_process.json','logs/view_stdout.log','logs/view_stderr.log'}
    manifest=[]
    for f in sorted(ROOT.rglob('*')):
        if not f.is_file():continue
        rel=f.relative_to(ROOT).as_posix()
        if rel in excluded or rel.startswith('cache/') or rel.startswith('tmp/') or '__pycache__' in rel:continue
        manifest.append({'path':rel,'bytes':f.stat().st_size,'sha256':sha(f)})
    save(ROOT/'artifact_manifest.json',{'time':stamp,'scope':'Stable current artifacts; mutable viewer/process and closing-state files excluded; external dependencies sealed by binding.json','files':manifest})
    final={'state':'COMPLETE','time':stamp,'binding_sha256':sha(ROOT/'binding.json'),'bound_files':len(binding['files']),
        'source_checkpoint_step_each':1200,'arms':p['arms'],'old_predictions_reused':138,'candidate_boxes':138,
        'new_optimizer_updates':0,'new_unique_generations':412,'candidate_decisions':414,'exact_input_reused_calls':2,
        'new_training_replays':0,'synthetic_compatibility_forwards':2,'synthetic_optimizations':0,'preflight_generations':0,
        'old1200_training_history':{'unique':3600,'actual':old['actual_new_optimizer_completions']+old['prior_pilot_updates_reused'],'replays':old['replayed_optimizer_steps']},
        'worker_exit':0,'audit_exit':0,'supervisor_exit':0,'numeric_audit':'PASS','paired_analysis':'PASS','visual_acceptance':'PASS',
        'visual_cases':visual['actual_cases'],'visual_panels':visual['actual_panels'],'all46_visually_reviewed':False,
        'same_author_local_audit':True,'independent_expert_truth':False,'reference_labels_possibly_incomplete':True,'independent_test':False,
        'artifact_manifest_sha256':sha(ROOT/'artifact_manifest.json'),'numeric_audit_sha256':sha(ROOT/'review/numeric_audit.json'),
        'visual_acceptance_sha256':sha(ROOT/'review/visual_acceptance.json'),'results_url':'http://127.0.0.1:7958/',
        'fixed_primary_metrics':[r for r in s['metrics'] if r['iou']==.5 and r['policy']=='reject_only'],
        'automatic_post_training':False,'old_followup_status':'PAUSED','next_action':'Wait for human interpretation and annotation; no recursive inference/training.'}
    save(ROOT/'review/completion_receipt.json',final)
    save(ROOT/'review/completion_seal.json',{'completion_receipt_sha256':sha(ROOT/'review/completion_receipt.json'),
        'artifact_manifest_sha256':sha(ROOT/'artifact_manifest.json'),'time':stamp})
    print(json.dumps({'state':'COMPLETE','generations':412,'updates':0,'artifact_files':len(manifest)}),flush=True)

if __name__=='__main__':main()
