"""Same-author CPU integrity audit; never a prediction correctness score."""
from shared import *
import sys,csv,gc,traceback
P=read(ROOT/'protocol.json');sys.path.insert(0,P['dependency_root'])
import numpy as np
import torch
from formats import decode_boxes

def csvout(name,rows,fields=None):
    with (ROOT/'results'/name).open('x',encoding='utf-8-sig',newline='') as f:
        fields=fields or list(rows[0]);w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def digest(state):
    h=hashlib.sha256()
    for n in sorted(state):
        x=state[n].detach().cpu().contiguous();t=hashlib.sha256()
        t.update(str(x.dtype).encode());t.update(str(tuple(x.shape)).encode());t.update(x.view(torch.uint8).numpy().tobytes())
        h.update(n.encode());h.update(t.hexdigest().encode())
    return h.hexdigest()

def independent_decode(raw,w,h):
    try:v,_=json.JSONDecoder().raw_decode(raw.lstrip())
    except ValueError:return []
    if not isinstance(v,list):return []
    boxes=[]
    for r in v:
        if not isinstance(r,list) or len(r)!=4 or any(isinstance(x,bool) or not isinstance(x,(int,float)) for x in r):continue
        a=np.asarray(r,dtype=np.float64)
        if np.isfinite(a).all() and 0<=a[0]<a[2]<=1000 and 0<=a[1]<a[3]<=1000:boxes.append((a*np.array([w,h,w,h])/1000).tolist())
    return boxes

def main():
    assert read(ROOT/'review/worker_exit.json')['exit_code']==0
    assert all(P['evaluation'][x] is False for x in ['automatic_F1','automatic_TP_FP_FN','automatic_accuracy_judgment'])
    binding=verify_binding(True);pre=read(ROOT/'review/gpu_preflight.json');assert pre['state']=='PASS' and pre['binding_sha256']==binding
    rows=journal();order=read(ROOT/'data/order.json')['updates'];refs=read(ROOT/'data/input_manifest.json')
    expected=[(a,b['step'],b['tasks']) for a in P['arms'] for b in order]
    starts=[r for r in rows if r['event']=='update_start'];ends=[r for r in rows if r['event']=='update_complete']
    assert len(starts)==len(ends)==2400
    assert [(r['arm'],r['step'],r['task_ids']) for r in starts]==expected
    assert [(r['arm'],r['step'],r['task_ids']) for r in ends]==expected
    for a in P['arms']:
        inputs={r['task_id']:r for r in refs['arms'][a]}
        for r in starts:
            if r['arm']==a:assert r['input_sha256']==[inputs[t]['input_sha256'] for t in r['task_ids']]
    assert all(r['optimizer_step']==r['step'] and r['auxiliary_loss']==0 and
       all(math.isfinite(r[k]) for k in ['loss','primary_loss','grad_norm']) for r in ends)
    attempts=[r for r in rows if r['event']=='amp_attempt_start' and r['phase']=='real']
    skips=[r for r in rows if r['event']=='amp_skipped_update'];real_skips=[r for r in skips if r['phase']=='real']
    assert len(attempts)==2400+len(real_skips)<=2560 and len(skips)<=24
    assert all(r['optimizer_unchanged'] for r in skips)
    assert sum(r['event']=='synthetic_update_complete' for r in rows)==6
    checkpoints=[r for r in rows if r['event']=='checkpoint_saved'];assert len(checkpoints)==8
    assert {(r['arm'],r['step']) for r in checkpoints}=={(a,s) for a in P['arms'] for s in [300,600,900,1200]}
    checks=[]
    for arm in P['arms']:
        proof=pre['arms'][arm];spec=P['adapter_specs'][arm]
        for rec in [proof['initial_record']]+[r for r in checkpoints if r['arm']==arm]:
            path=ROOT/rec['path'];assert sha(path)==rec['file_sha256'];ck=torch.load(path,map_location='cpu',weights_only=False)
            assert len(ck['adapter'])==spec['tensors'] and sum(t.numel() for t in ck['adapter'].values())==spec['elements']
            assert set(ck['adapter'])==set(proof['model_info']['trainable_names'])
            assert all(t.dtype==torch.float32 and torch.isfinite(t).all() for t in ck['adapter'].values())
            assert digest(ck['adapter'])==rec['adapter_sha256'] and ck['step']==rec['step']
            assert ck['protocol_sha256']==sha(ROOT/'protocol.json') and ck['order_sha256']==sha(ROOT/'data/order.json')
            assert ck['frozen_numeric_sha256']==proof['frozen_numeric_sha256']
            assert set(ck['rng'])=={'python','numpy','torch','cuda'} and ck['scaler']['scale']>0
            states=ck['optimizer']['state'];assert len(states)==(spec['tensors'] if ck['step'] else 0)
            for v in states.values():assert int(v['step'])==ck['step'] and torch.isfinite(v['exp_avg']).all() and torch.isfinite(v['exp_avg_sq']).all()
            checks.append({'arm':arm,'step':ck['step'],'tensor_count':spec['tensors'],'file_sha256':rec['file_sha256']})
            del ck;gc.collect()
    lock=read(ROOT/'results/evaluation.lock.json');assert lock['binding_sha256']==binding
    boundary=next(i for i,r in enumerate(rows) if r['event']=='all_training_locked')
    assert not any(r['event']=='generation_start' for r in rows[:boundary])
    selected={r['arm']:r for r in lock['checkpoints']}
    genstarts=[r for r in rows if r['event']=='generation_start'];genends=[r for r in rows if r['event']=='generation_complete']
    losses=[r for r in rows if r['event']=='development_loss_complete']
    assert len(genstarts)==len(genends)==len(losses)==92
    assert [(r['arm'],r['id']) for r in genstarts]==[(r['arm'],r['id']) for r in genends]
    assert len({(r['arm'],r['id']) for r in genends})==92 and len({(r['arm'],r['id']) for r in losses})==92
    assert all(not r['any_grad'] and math.isfinite(r['primary_loss']) for r in losses)
    meta={(r['arm'],r['id']):r for r in refs['development']};labels={r['id']:r for r in read(ROOT/'data/development_labels.json')['records']}
    for r in losses:assert r['input_sha256']==meta[(r['arm'],r['id'])]['loss']['input_sha256']
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(P['model_path'],local_files_only=True,trust_remote_code=False)
    answers=[];coordinates=[];predictions={}
    for r in genends:
        path=ROOT/r['output_path'];assert sha(path)==r['output_sha256'];raw=read(path);im=labels[r['id']]
        assert raw['input_sha256']==meta[(r['arm'],r['id'])]['generation']['input_sha256']
        assert raw['image_sha256']==im['sha256'] and raw['checkpoint_sha256']==selected[r['arm']]['file_sha256']
        assert raw['optimizer_updates_during_evaluation']==0 and raw['step']==1200
        assert tokenizer.decode(raw['token_ids'],skip_special_tokens=True,clean_up_tokenization_spaces=False)==raw['raw_output']
        parsed=decode_boxes(raw['raw_output'],im['width'],im['height']);assert parsed==raw['parsed']
        independent=independent_decode(raw['raw_output'],im['width'],im['height'])
        assert len(independent)==len(parsed['boxes'])
        if independent:assert np.allclose(independent,parsed['boxes'],rtol=0,atol=1e-9)
        predictions[(r['arm'],r['id'])]={'output_path':r['output_path'],'output_sha256':r['output_sha256'],
            'raw_output':raw['raw_output'],'parsed':parsed,'generated_tokens':raw['generated_tokens']}
        answers.append({'arm':r['arm'],'id':r['id'],'output_path':r['output_path'],'output_sha256':r['output_sha256'],
              'schema_ok':parsed['schema_ok'],'wall_stop':raw['wall_stop'],'cap_hit':raw['cap_hit'],'human_review':'pending'})
        for i,b in enumerate(parsed['boxes']):coordinates.append(dict(arm=r['arm'],id=r['id'],index=i,x1=b[0],y1=b[1],x2=b[2],y2=b[3]))
    for arm in P['arms']:
        terminal=read(ROOT/'results/predictions'/arm/'terminal.json')
        assert not terminal['any_grad'] and terminal['adapter_sha256']==selected[arm]['adapter_sha256']
        assert terminal['frozen_numeric_sha256']==pre['arms'][arm]['frozen_numeric_sha256']
    parent=Path(P['source_root']);parentbinding=read(ROOT/'review/parent_result_binding.json')
    for r in parentbinding['files']:assert Path(r['path']).stat().st_size==r['bytes'] and sha(r['path'])==r['sha256']
    inherited=read(parent/'results/gallery.json')['records'];gallery=[]
    for im in inherited:
        preds={}
        for key,pr in im['predictions'].items():
            raw=read(parent/pr['output_path']);assert sha(parent/pr['output_path'])==pr['output_sha256']
            assert tokenizer.decode(raw['token_ids'],skip_special_tokens=True,clean_up_tokenization_spaces=False)==raw['raw_output']
            assert raw['input_sha256']==meta[(P['arms'][0],im['id'])]['generation']['input_sha256']
            independent=independent_decode(raw['raw_output'],im['width'],im['height'])
            assert len(independent)==len(pr['parsed']['boxes'])
            if independent:assert np.allclose(independent,pr['parsed']['boxes'],rtol=0,atol=1e-9)
            preds['parent_initial' if key.startswith('0:') else 'P0_parent_B']={**pr,'inherited':True,'output_path':str(parent/pr['output_path'])}
        for arm in P['arms']:preds[arm]=predictions[(arm,im['id'])]
        gallery.append({**im,'predictions':preds})
    summary=[]
    for arm in P['arms']:
        ls=[r for r in losses if r['arm']==arm];assert len(ls)==46
        summary.append({'arm':arm,'step':1200,'images':46,'image_mean_CE':sum(r['primary_loss'] for r in ls)/46,
          'token_weighted_CE':sum(r['primary_loss']*r['primary_tokens'] for r in ls)/sum(r['primary_tokens'] for r in ls)})
    csvout('training_loss.csv',[{k:r[k] for k in ['arm','step','loss','primary_loss','grad_norm','amp_scale','seconds','input_tokens','supervised_tokens']} for r in ends])
    csvout('development_loss.csv',summary);csvout('raw_answers.csv',answers)
    csvout('coordinates.csv',coordinates,['arm','id','index','x1','y1','x2','y2'])
    dump(ROOT/'results/gallery.json',{'records':gallery,'human_review':'pending','automatic_correctness_scoring':False},new=True)
    dump(ROOT/'results/summary.json',{'development_loss':summary,'new_generations':92,'inherited_answers':92,'human_review':'pending'},new=True)
    receipt={'state':'PASS','time':utc(),'binding_sha256':binding,'unique_real_updates':2400,'actual_real_AMP_attempts':len(attempts),
      'AMP_skips':len(skips),'new_synthetic_successful_updates':6,'synthetic_replay_updates':2,'new_generations':92,
      'inherited_answers':92,'development_loss_forwards':92,'checkpoint_checks':checks,'independent_NumPy_coordinate_decode':True,
      'token_decode_matches':True,'automatic_correctness_scoring':False,'human_review':'pending','technical_visual_review':'pending',
      'CE_limitation':'Independent aggregation of scalar CE only, no saved-logit CE recomputation',
      'review_scope':'Same-author local integrity checks, not independent P2'}
    dump(ROOT/'review/integrity_audit.json',receipt,new=True);event('integrity_audit_PASS',**{k:v for k,v in receipt.items() if k!='time'})
    (ROOT/'results/experiment_record.md').write_text('两组参数位置对照，固定最终1200步。\n\n新增真实更新2400，合成优化6（含2次合成重放），新生成92，继承原始回答92。\n\n不计算F1或自动正确性。开发CE下降不能替代人工正确性判断。46张仍为已用开发图。\n\n完整性通过，技术读图与人工正确性核查待完成。\n',encoding='utf-8')

if __name__=='__main__':
    try:main()
    except BaseException as e:
        event('audit_failed',error=repr(e),traceback=traceback.format_exc());traceback.print_exc();sys.exit(1)
