"""Prepare a separately frozen B-only scope; never modifies the cancelled study."""
from pathlib import Path
import ast, copy, datetime, hashlib, json, shutil

STAGE=Path(__file__).resolve().parents[1]
OLD=Path('D:/classification/MD知识替换三组1200步对照_20261026')
DEST=Path('D:/classification/MD知识单组B1200步实验_20261026')
OLD_BINDING='bb0134ef98ef2c36c2f1b558cb85ad550ca7f5feca1b88746350995628f7167d'
OLD_PROTOCOL='1e9b76061f221548d0cbf7e8880a205f1d244dd324344b591d7bf9b5dc8cb463'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def text(p,s):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s,encoding='utf-8')
def change(s,a,b,n=None):
    count=s.count(a);assert count and (n is None or count==n),(a,count,n)
    return s.replace(a,b)

def main():
    assert sha(OLD/'binding.json')==OLD_BINDING
    assert sha(OLD/'protocol.json')==OLD_PROTOCOL
    for name in ['worker_exit','supervisor_exit','train_wrapper_exit']:
        assert read(OLD/f'review/{name}.json').get('exit_code',read(OLD/f'review/{name}.json').get('worker_launcher_exit_code'))==4294967295
    assert read(OLD/'review/user_B_only_stop_request.json')['human_instruction']=='只需要做B'
    assert not (STAGE/'protocol.json').exists(),'Preparation is one-shot'
    for name in ['code','web','data','results','logs','tmp','cache','manual_review','review/qa']:(STAGE/name).mkdir(parents=True,exist_ok=True)
    shutil.copytree(OLD/'data',STAGE/'data',dirs_exist_ok=True)
    for name in ['runtime.py','shared.py','formats.py','run.py','supervise.py','audit.py','view_server.py','check_source.py','freeze.py']:
        shutil.copyfile(OLD/'code'/name,STAGE/'code'/name)
    shutil.copytree(OLD/'web',STAGE/'web',dirs_exist_ok=True)
    for name in ['initial_state.pt','gpu_budget_anchor.json','pilot_visual_cases.json']:
        shutil.copyfile(OLD/'review'/name,STAGE/'review'/name)
    for name in ['binding.json','protocol.json','review/gpu_preflight.json','review/preflight_wrapper_exit.json',
                 'review/user_B_only_stop_request.json','review/worker_exit.json','review/supervisor_exit.json','review/train_wrapper_exit.json']:
        target=STAGE/'review/source_ABC'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(OLD/name,target)
    original=read(OLD/'protocol.json');p=copy.deepcopy(original)
    p.update(experiment='User MD knowledge B-only1200 training and manual review',production_root=str(DEST),
        authorization='Latest human instruction: 只需要做B. Cancels A/C, retains B1200 and local execution.',
        arms=['B_knowledge'],comparison_boundary='Single B condition. No concurrent A/C comparison and no automatic performance claim.')
    p['evaluation'].update(whole_image_generations=92,common_untrained_baseline=46,trained_global_generations=46,
        loss_forwards=92,baseline='Same original initial state with the identical B/MD prompt on46 development images',
        all_stage_locks_before_evaluation=True)
    p['budget'].update(real_optimizer_unique_updates=1200,actual_update_starts_max=1280,generation_calls_max=92,
        synthetic_optimizer_updates_max=0,synthetic_generation_calls_max=0,
        anchor='Inherited original local-study anchor, including cancelled A time; no wall-clock reset',
        artifact_scope='Cancelled ABC and B-only roots combined remain <=4GiB')
    p['preflight_reuse']={'binding_path':str(OLD/'binding.json'),'binding_sha256':OLD_BINDING,
        'protocol_sha256':OLD_PROTOCOL,'gpu_preflight_path':str(OLD/'review/gpu_preflight.json'),
        'gpu_preflight_sha256':sha(OLD/'review/gpu_preflight.json'),
        'initial_state_sha256':sha(OLD/'review/initial_state.pt'),
        'scope':'Same local device/runtime/model/train settings/B prompt and all B input tensors; reuse recorded GPU preflight, zero new preflight optimization/generation.'}
    p['cancelled_ABC_history']={'root':str(OLD),'completed_A_updates':200,'update_starts':201,
        'uncompleted_or_uncertain_starts':1,'B_updates':0,'C_updates':0,'real_generations':0,
        'A_weights_used_for_B':False,'resume_cancelled_study':False}
    assert p['training']==original['training'] and p['adapter']==original['adapter'] and p['input']==original['input']
    write(STAGE/'protocol.json',p)
    # Keep only the B input manifest; the actual B metadata remains byte-for-value identical.
    manifest=read(OLD/'data/input_manifest.json')
    manifest['arms']={'B_knowledge':manifest['arms']['B_knowledge']}
    manifest['development']=[r for r in manifest['development'] if r['arm']=='B_knowledge']
    write(STAGE/'data/input_manifest.json',manifest)

    s=(STAGE/'code/shared.py').read_text(encoding='utf-8')
    s=change(s,"for arm in ['A_basic','B_knowledge','C_unrelated_length_control']","for arm in read(ROOT/'protocol.json')['arms']",1)
    s=change(s,"new_bytes = sum(x.stat().st_size for x in ROOT.rglob('*') if x.is_file())",
        "new_bytes = sum(x.stat().st_size for x in ROOT.rglob('*') if x.is_file())\n    cancelled_root=Path(p['cancelled_ABC_history']['root'])\n    new_bytes += sum(x.stat().st_size for x in cancelled_root.rglob('*') if x.is_file())",1)
    text(STAGE/'code/shared.py',s)
    for name in ['run.py','supervise.py','audit.py']:
        s=(STAGE/'code'/name).read_text(encoding='utf-8')
        s=change(s,"review/gpu_preflight.json","review/preflight_reuse.json")
        s=change(s,"pre['binding_sha256']==binding","pre['source_binding_sha256']==P['preflight_reuse']['binding_sha256']") if name!='supervise.py' else s
        if name=='supervise.py':
            s=change(s,"assert binding==pre['binding_sha256']","assert pre['source_binding_sha256']==p['preflight_reuse']['binding_sha256']",1)
        if name=='run.py':
            s=change(s,'len(checkpoints)==12','len(checkpoints)==4',1)
            s=s.replace('3600','1200').replace('276','92')
            s=change(s,"event('all_training_locked',checkpoints=3","event('all_training_locked',checkpoints=1",1)
        if name=='audit.py':
            s=s.replace('3600','1200').replace('276','92')
            s=change(s,'len(checkpoints)==12','len(checkpoints)==4',1)
            s=change(s,"sum(r['event']=='synthetic_update_complete' for r in rows)==3","sum(r['event']=='synthetic_update_complete' for r in rows)==0",1)
            s=change(s,"assert ck['protocol_sha256']==sha(ROOT/'protocol.json') and ck['order_sha256']==sha(ROOT/'data/order.json')",
                "assert ck['protocol_sha256']==(P['preflight_reuse']['protocol_sha256'] if r['step']==0 else sha(ROOT/'protocol.json'))\n        assert ck['order_sha256']==sha(ROOT/'data/order.json')",1)
            s=change(s,'# MD全文替换：原A/B/C三组1200步实验记录','# MD全文：B单组1200步实验记录',1)
            s=change(s,'A保留原基础提示，B逐例输入用户MD全文，C为等token长度中文无关资料；只有坐标答案监督。',
                '仅运行B：逐例输入用户MD全文；只有坐标答案监督。按用户最新命令取消A/C，不再构成三组对照。',1)
            s=change(s,'合成预检成功优化3次，另有2次warm前向及1次两token合成生成；真实预检优化0、真实预检生成0。',
                '复用原实验已通过的GPU预检：历史合成优化3次与两token生成1次，不在本B单组重复；本B单组新增预检优化0、生成0。正式加载模型有2次合成warm前向，不更新参数。取消的A有200次完成、201次开始，第201未完成；A状态不用于B。',1)
            s=change(s,'共同原始模型在A/B/C三种提示下分别评估，不能把单个提示的基线通用于其他提示；不生成或评分理由。',
                '相同原始模型与固定1200步B均使用相同MD知识提示，各评46图；不生成或评分理由。',1)
            s=change(s,"'synthetic_updates':3","'synthetic_updates':0,'inherited_preflight_synthetic_updates':3",1)
        text(STAGE/'code'/name,s)
    s=(STAGE/'code/freeze.py').read_text(encoding='utf-8')
    s=change(s,"for name in ['README.md','protocol.json']:","for name in ['README.md','protocol.json','review/preflight_reuse.json','review/initial_state.pt','review/gpu_budget_anchor.json']:",1)
    text(STAGE/'code/freeze.py',s)
    s=(STAGE/'code/check_source.py').read_text(encoding='utf-8')
    s=change(s,"len(refs['development'])==138","len(refs['development'])==46",1)
    text(STAGE/'code/check_source.py',s)
    s=(STAGE/'web/app.js').read_text(encoding='utf-8')
    s=s.replace('三组训练完成，开始统一推理','B组训练完成，开始推理').replace('/ 3600','/ 1200').replace('/276','/92')
    s=s.replace("['A_basic','B_knowledge','C_unrelated_length_control']","['B_knowledge']")
    s=s.replace('合成预检更新 ${s.synthetic_updates_completed}/3','本轮新增预检更新 ${s.synthetic_updates_completed}/0')
    s=s.replace('训练开始后显示三组主要任务损失','训练开始后显示B组主要任务损失')
    text(STAGE/'web/app.js',s)
    s=(STAGE/'web/index.html').read_text(encoding='utf-8')
    s=s.replace('MD知识替换 · A/B/C对照 · 固定 1200 步','仅B组 · 每图输入MD全文 · 固定 1200 步')
    s=s.replace('0 / 3600','0 / 1200').replace('max="3600"','max="1200"')
    s=s.replace('三组完成训练后统一推理','B组完成训练后开始推理')
    s=s.replace('<article><h3>A · 基础提示</h3><p>图片＋原定位要求</p></article>','')
    s=s.replace('<article><h3>C · 等长无关中文</h3><p>图片＋等token中文无关资料＋定位要求</p></article>','')
    s=s.replace('三组沿用同一批旧图片、框和配对顺序。','B组沿用原图片、框和配对顺序。A/C已取消，A的200步完成记录另行保留。')
    s=s.replace('未训练Qwen＋各自文本','未训练Qwen＋相同MD').replace('三组主要任务训练损失曲线','B组主要任务训练损失曲线')
    text(STAGE/'web/index.html',s)

    pre=read(OLD/'review/gpu_preflight.json');assert pre['state']=='PASS' and pre['binding_sha256']==OLD_BINDING
    assert read(OLD/'review/preflight_wrapper_exit.json')['exit_code']==0
    pre.pop('binding_sha256');pre.update(source_binding_sha256=OLD_BINDING,
        validation_kind='REUSED_EXISTING_GPU_PREFLIGHT_WITH_CPU_SUBSET_EQUIVALENCE',
        new_synthetic_updates_started=0,new_synthetic_updates_completed=0,new_synthetic_generation_calls=0,
        reused_gpu_preflight_sha256=sha(OLD/'review/gpu_preflight.json'))
    pre['forecast'].update(worst_length_training_seconds=pre['forecast']['max_synthetic_batch_seconds']*1200,
        reserve_seconds=92*90+1800,scope='One B arm only; maximum measured batch time plus92 generation time caps and CPU reserve')
    anchor=read(STAGE/'review/gpu_budget_anchor.json')
    pre['forecast']['remaining_wall_seconds']=86400-(datetime.datetime.now(datetime.timezone.utc).timestamp()-anchor['started_unix'])
    pre['forecast']['fits_authorized_wall_budget']=pre['forecast']['worst_length_training_seconds']+pre['forecast']['reserve_seconds']<pre['forecast']['remaining_wall_seconds']
    assert pre['forecast']['fits_authorized_wall_budget']
    write(STAGE/'review/preflight_reuse.json',pre)
    text(STAGE/'README.md','# 用户MD知识：仅B组1200步\n\n用户最新要求“只需要做B”。只运行B_knowledge，从原始共同初态开始；不接续A状态。\n沿用原275训练图、46已用开发图和框；每图训练与推理输入用户MD全文；无流程/理由辅助监督。\n固定1200步。保存300/600/900/1200；最终权重锁定后，对相同MD提示下的原始模型和1200步模型各生成46张，合计92次。\n不计算F1或自动判断正确性，由用户人工核查。原A200完成、201开始记录保留；C未开始。\n复用此前已通过的环境与恢复预检，不重复合成优化。24小时上限沿用原计时起点；原ABC与本根合计产物不超过4GiB。\n进度与核查地址：http://127.0.0.1:7962/\n')
    write(STAGE/'review/human_authorization.json',{'recorded_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'latest':'只需要做B','prior_budget':'旧A/B/C对照，三组各1200步（推荐）','location':'用我本地电脑跑',
        'evaluation':'最后不要算F1了，我自己人工核查，判断的对不对','resolved_scope':'B only1200; A/C cancelled; same local MD, data, model and hyperparameters',
        'cancelled_A_completed':200,'cancelled_A_started':201,'new_B_preflight_optimization':0})
    text(STAGE/'review/background.py',(OLD/'review/background.py').read_text(encoding='utf-8').replace("['preflight','train','server']","['train','server']"))
    for path in (STAGE/'code').glob('*.py'):ast.parse(path.read_text(encoding='utf-8'))
    assert sha(STAGE/'code/runtime.py')==sha(OLD/'code/runtime.py')
    assert sha(STAGE/'data/prompts.json')==sha(OLD/'data/prompts.json')
    assert sha(STAGE/'data/order.json')==sha(OLD/'data/order.json')
    assert sha(STAGE/'review/initial_state.pt')==sha(OLD/'review/initial_state.pt')
    write(STAGE/'review/data_preparation.json',{'state':'PASS','old_binding_sha256':OLD_BINDING,
        'B_input_metadata_exactly_equal':True,'unchanged_runtime_and_B_prompt':True,'same_order':True,
        'same_initial_full_state':True,'source_train':275,'source_development':46,'no_A_state_reuse':True})
    print(json.dumps({'state':'B_ONLY_STAGED','root':str(STAGE),'gpu_updates':0,'generations':0},ensure_ascii=False))

if __name__=='__main__':main()
