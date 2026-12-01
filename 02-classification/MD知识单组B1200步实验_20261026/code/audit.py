"""Local CPU integrity audit. Correctness belongs to human review, without scoring."""
from shared import *
import csv, gc, sys, traceback
P=read(ROOT/'protocol.json')
sys.path.insert(0,P['dependency_root'])
import numpy as np
import torch
from formats import decode_boxes


def csvout(path, rows, columns=None):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8-sig',newline='') as out:
        columns=columns or (list(rows[0]) if rows else ['none'])
        writer=csv.DictWriter(out,fieldnames=columns);writer.writeheader();writer.writerows(rows)


def adapter_digest(state):
    h=hashlib.sha256()
    for name in sorted(state):
        value=state[name].detach().cpu().contiguous();t=hashlib.sha256()
        t.update(str(value.dtype).encode());t.update(str(tuple(value.shape)).encode())
        t.update(value.view(torch.uint8).numpy().tobytes())
        h.update(name.encode());h.update(t.hexdigest().encode())
    return h.hexdigest()


def np_decode(raw,w,h):
    # Independent coordinate conversion only; never compare to an annotation.
    try:value,_=json.JSONDecoder().raw_decode(raw.lstrip())
    except ValueError:return []
    if not isinstance(value,list):return []
    accepted=[]
    for item in value:
        if not isinstance(item,list) or len(item)!=4 or any(isinstance(x,bool) or not isinstance(x,(int,float)) for x in item):continue
        a=np.asarray(item,dtype=np.float64)
        if not np.isfinite(a).all() or not (0<=a[0]<a[2]<=1000 and 0<=a[1]<a[3]<=1000):continue
        accepted.append((a*np.array([w,h,w,h])/1000).tolist())
    return accepted


def main():
    assert read(ROOT/'review/worker_exit.json')['worker_launcher_exit_code']==0
    assert not any(P['evaluation'][k] for k in ['automatic_F1','automatic_TP_FP_FN','automatic_accuracy_judgment'])
    binding=verify_binding(full=True)
    rows=journal();event('integrity_audit_started',pid=os.getpid())
    pre=read(ROOT/'review/preflight_reuse.json');assert pre['state']=='PASS' and pre['source_binding_sha256']==P['preflight_reuse']['binding_sha256']
    tasks={x['task_id']:x for x in read(ROOT/'data/tasks.json')['tasks']}
    order=read(ROOT/'data/order.json')['updates'];refs=read(ROOT/'data/input_manifest.json')
    starts=[r for r in rows if r['event']=='update_start'];completed=[r for r in rows if r['event']=='update_complete']
    assert len(starts)==len(completed)==1200
    expected=[(arm,o['step'],o['tasks']) for arm in P['arms'] for o in order]
    assert [(r['arm'],r['step'],r['task_ids']) for r in starts]==expected
    assert [(r['arm'],r['step'],r['task_ids']) for r in completed]==expected
    assert len({(r['arm'],r['step']) for r in completed})==1200
    for arm in P['arms']:
        manifest={r['task_id']:r for r in refs['arms'][arm]}
        for start in [r for r in starts if r['arm']==arm]:
            assert start['input_sha256']==[manifest[t]['input_sha256'] for t in start['task_ids']]
    for row in completed:
        assert row['optimizer_step']==row['step'] and all(math.isfinite(row[k]) for k in ['loss','primary_loss','auxiliary_loss','grad_norm'])
        assert abs(row['loss']-row['primary_loss']-.2*row['auxiliary_loss'])<2e-5
        assert row['auxiliary_loss']==0
    attempts=[r for r in rows if r['event']=='amp_attempt_start' and r['phase']=='real']
    skipped=[r for r in rows if r['event']=='amp_skipped_update'];real_skips=[r for r in skipped if r['phase']=='real']
    assert len(attempts)==1200+len(real_skips) and len(attempts)<=P['budget']['actual_update_starts_max'] and len(skipped)<=24
    assert all(r['optimizer_unchanged'] for r in skipped)
    assert sum(r['event']=='synthetic_update_complete' for r in rows)==0
    checkpoints=[r for r in rows if r['event']=='checkpoint_saved']
    assert len(checkpoints)==4 and {(r['arm'],r['step']) for r in checkpoints}=={(a,s) for a in P['arms'] for s in P['training']['checkpoints']}
    ckresults=[]
    for r in [pre['initial_record']]+checkpoints:
        path=ROOT/r['path'];assert sha(path)==r['file_sha256']
        ck=torch.load(path,map_location='cpu',weights_only=False)
        assert len(ck['adapter'])==144 and all(v.dtype==torch.float32 and torch.isfinite(v).all() for v in ck['adapter'].values())
        assert set(ck['adapter'])==set(pre['model_info']['trainable_names'])
        assert adapter_digest(ck['adapter'])==r['adapter_sha256']
        assert sum(v.numel() for v in ck['adapter'].values())==2949120
        assert ck['step']==r['step'] and ck['initial_adapter_sha256']==pre['initial_adapter_sha256']
        assert ck['protocol_sha256']==(P['preflight_reuse']['protocol_sha256'] if r['step']==0 else sha(ROOT/'protocol.json'))
        assert ck['order_sha256']==sha(ROOT/'data/order.json')
        assert ck['frozen_numeric_sha256']==pre['frozen_numeric_sha256']
        assert set(ck['rng'])=={'python','numpy','torch','cuda'} and ck['scaler']['scale']>0
        state=ck['optimizer']['state'];assert len(state)==(144 if r['step'] else 0)
        for v in state.values():
            assert int(v['step'])==r['step'] and torch.isfinite(v['exp_avg']).all() and torch.isfinite(v['exp_avg_sq']).all()
        ckresults.append({'path':r['path'],'step':r['step'],'keys':144,'optimizer_finite':True,'file_sha256':r['file_sha256']})
        del ck;gc.collect()
    lock=read(ROOT/'results/evaluation.lock.json');assert lock['binding_sha256']==binding
    stage_refs={(r['step'],r['arm']):r for r in lock['checkpoints']};stage_refs.update({(0,a):lock['common_initial'] for a in P['arms']})
    devrefs={(r['arm'],r['id']):r for r in refs['development']}
    locked_index=next(i for i,r in enumerate(rows) if r['event']=='all_training_locked')
    assert not any(r['event']=='generation_start' for r in rows[:locked_index])
    begun=[r for r in rows if r['event']=='generation_start'];ended=[r for r in rows if r['event']=='generation_complete']
    assert len(begun)==len(ended)==92
    assert [(r['arm'],r['step'],r['id']) for r in begun]==[(r['arm'],r['step'],r['id']) for r in ended]
    assert len({(r['arm'],r['step'],r['id']) for r in ended})==92
    labels={r['id']:r for r in read(ROOT/'data/development_labels.json')['records']}
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(P['model_path'],local_files_only=True,trust_remote_code=False)
    decoded={};coordinates=[];answers=[];raw_records={}
    for r in ended:
        path=ROOT/r['output_path'];assert sha(path)==r['output_sha256']
        raw=read(path);im=labels[r['id']]
        assert (raw['arm'],raw['step'],raw['id'])==(r['arm'],r['step'],r['id'])
        assert raw['input_sha256']==devrefs[(r['arm'],r['id'])]['generation']['input_sha256']
        assert raw['checkpoint_sha256']==stage_refs[(r['step'],r['arm'])]['file_sha256']
        assert tokenizer.decode(raw['token_ids'],skip_special_tokens=True,clean_up_tokenization_spaces=False)==raw['raw_output']
        assert raw['image_sha256']==im['sha256'] and raw['optimizer_updates_during_evaluation']==0
        parsed=decode_boxes(raw['raw_output'],im['width'],im['height']);assert parsed==raw['parsed']
        independent=np_decode(raw['raw_output'],im['width'],im['height']);assert len(independent)==len(parsed['boxes'])
        if independent:assert np.allclose(np.asarray(independent),np.asarray(parsed['boxes']),rtol=0,atol=1e-9)
        key=(r['step'],r['arm']);decoded.setdefault(key,{})[r['id']]=parsed
        raw_records[(r['step'],r['arm'],r['id'])]={'output_path':r['output_path'],'output_sha256':r['output_sha256'],
             'raw_output':raw['raw_output'],'parsed':parsed,'generated_tokens':raw['generated_tokens']}
        answers.append({'step':r['step'],'arm':r['arm'],'id':im['id'],'filename':im['filename'],
            'prediction_boxes':len(parsed['boxes']),'json_ok':parsed['json_ok'],'schema_ok':parsed['schema_ok'],
            'invalid_coordinates':parsed['invalid_boxes'],'cap_hit':raw['cap_hit'],'wall_stop':raw['wall_stop'],
            'seconds':raw['seconds'],'output_path':r['output_path'],'output_sha256':r['output_sha256'],'human_review':'pending'})
        for kind,boxes in [('legacy_reference',im['boxes']),('prediction',parsed['boxes'])]:
            for i,b in enumerate(boxes):
                coordinates.append({'step':r['step'],'arm':r['arm'],'id':im['id'],'filename':im['filename'],
                    'kind':kind,'index':i,'x1':b[0],'y1':b[1],'x2':b[2],'y2':b[3]})
    for step,arm in sorted(decoded):
        assert set(decoded[(step,arm)])==set(labels)
        terminal=read(ROOT/'results/predictions'/f'step_{step:04d}'/arm/'terminal.json')
        assert not terminal['any_grad'] and terminal['frozen_numeric_sha256']==pre['frozen_numeric_sha256']
        assert terminal['adapter_sha256']==stage_refs[(step,arm)]['adapter_sha256']
    losses=[r for r in rows if r['event']=='development_loss_complete']
    region_losses=[r for r in rows if r['event']=='training_region_loss_complete']
    assert len(losses)==92 and len(region_losses)==0
    assert len({(r['arm'],r['step'],r['id']) for r in losses})==92
    assert len({(r['arm'],r['step'],r['task_id']) for r in region_losses})==0
    assert all(not r['any_grad'] and math.isfinite(r['primary_loss']) for r in losses+region_losses)
    for r in losses:assert r['input_sha256']==devrefs[(r['arm'],r['id'])]['loss']['input_sha256'] and r['primary_tokens']>0
    devsummary=[]
    for step,arm in sorted(decoded):
        selected=[r for r in losses if r['step']==step and r['arm']==arm];assert len(selected)==46
        devsummary.append({'step':step,'arm':arm,'images':46,
            'image_mean_CE':sum(r['primary_loss'] for r in selected)/46,
            'token_weighted_CE':sum(r['primary_loss']*r['primary_tokens'] for r in selected)/sum(r['primary_tokens'] for r in selected)})
    csvout(ROOT/'results/开发损失.csv',devsummary)
    csvout(ROOT/'results/原始回答清单.csv',answers)
    csvout(ROOT/'results/格式异常.csv',[r for r in answers if not r['schema_ok']],list(answers[0]))
    csvout(ROOT/'results/原图坐标.csv',coordinates)
    csvout(ROOT/'results/训练损失.csv',[{k:r[k] for k in ['arm','step','loss','primary_loss','auxiliary_loss','grad_norm','amp_scale','seconds','input_tokens','supervised_tokens']} for r in completed])
    gallery=[]
    for im in labels.values():
        gallery.append({k:v for k,v in im.items() if k!='boxes'} | {'legacy_reference_boxes':im['boxes'],
            'predictions':{f'{step}:{arm}':raw_records[(step,arm,im['id'])] for step,arm in sorted(decoded)}})
    dump(ROOT/'results/gallery.json',{'records':gallery,'human_review':'pending','automatic_correctness_scoring':False,
         'scope':'46 previously used development images. Original boxes may omit targets; optional reference only.'},new=True)
    dump(ROOT/'results/summary.json',{'development_loss':devsummary,'counts':P['counts'],'final_step':1200,
        'automatic_correctness_scoring':False,'human_review':'pending','not_blind_test':True,
        'format_anomalies':sum(not x['schema_ok'] for x in answers)},new=True)
    report=['# MD全文：B单组1200步实验记录','',
        '按用户最新要求，不计算F1、TP/FP/FN或自动判定预测对错。请在结果页人工核查。旧框仅供参考，可能漏标。',
        '同作者CPU完整性核验，不是独立P2；46图为已使用开发图，不是盲测。',
        '仅运行B：逐例输入用户MD全文；只有坐标答案监督。按用户最新命令取消A/C，不再构成三组对照。',
        '沿用旧275训练图和46已用开发图、全部旧框、原配对顺序；不引入新29图重标和理由。','',
        f"实际成功优化1200次，实际AMP尝试{len(attempts)}次，AMP跳步{len(real_skips)}次；无自动恢复，无成功更新重放，旧实验不混入。",
        '复用原实验已通过的GPU预检：历史合成优化3次与两token生成1次，不在本B单组重复；本B单组新增预检优化0、生成0。正式加载模型有2次合成warm前向，不更新参数。取消的A有200次完成、201次开始，第201未完成；A状态不用于B。',
        '正式全图生成92次，开发CE前向92次，局部诊断0次；全部训练锁定后执行，评估更新0。','',
        '| 阶段 | 组别 | 开发CE（图像平均） | 开发CE（token加权） |','|---|---|---:|---:|']
    for r in devsummary:report.append(f"| {r['step']} | {r['arm']} | {r['image_mean_CE']:.6f} | {r['token_weighted_CE']:.6f} |")
    report+=['','CE下降不能替代预测正确性的人工作证；已有开发标注不完整也会影响CE解释。',
        '开发CE只核对原始标量与加权汇总，没有保存完整logits，不声称独立重算CE。',
        '相同原始模型与固定1200步B均使用相同MD知识提示，各评46图；不生成或评分理由。',
        '仅评固定最终1200；300/600/900只保存权重。旧英文B与新中文长MD同时存在语言和长度差异，旧B只作历史参考。',
        '技术读图仅核对页面展示、框和源坐标；预测是否正确由用户决定，当前人工核查尚未完成。']
    (ROOT/'results/实验记录.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    receipt={'state':'PASS','time':utc(),'binding_sha256':binding,'actual_update_starts':len(starts),
        'actual_successful_updates':1200,'unique_successful_updates':1200,'real_AMP_attempts':len(attempts),
        'real_AMP_skips':len(real_skips),'AMP_skips_including_preflight':len(skipped),'replayed_successful_updates':0,
        'synthetic_updates':0,'inherited_preflight_synthetic_updates':3,'new_generations':92,'development_loss_forwards':92,'region_training_loss_forwards':0,
        'checkpoint_audit':ckresults,'numpy_coordinate_decode_matches':True,'token_ids_decode_matches':True,
        'source_SHA_verified':True,'development_no_grad':True,'technical_visual_acceptance_pending':True,
        'human_prediction_correctness_review':'pending','automatic_correctness_scoring':False,
        'scope':'Same-author local integrity audit; not independent P2',
        'CE_limitation':'Independent aggregation of saved scalar CE, not recomputation from logits.'}
    dump(ROOT/'review/integrity_audit.json',receipt,new=True)
    event('integrity_audit_PASS',new_generations=92,unique_updates=1200)
    print(json.dumps({'state':'INTEGRITY_AUDIT_PASS','human_review':'pending','automatic_correctness_scoring':False}),flush=True)


if __name__=='__main__':
    try:main()
    except BaseException as error:
        failure={'state':'FAIL','time':utc(),'error':repr(error),'traceback':traceback.format_exc()}
        dump(ROOT/'review'/('audit_failure_'+str(os.getpid())+'.json'),failure,new=True)
        event('integrity_audit_failed',**failure);traceback.print_exc();sys.exit(1)
