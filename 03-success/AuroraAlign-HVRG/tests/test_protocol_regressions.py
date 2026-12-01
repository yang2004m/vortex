"""Behavioral regressions for the defects in the legacy research pipeline."""
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'experiments'))
from hvrg_utils.common import load_config
from hvrg_utils.protocol import cache_key,checked_crop,uniform_proposals,require_caption_table,Calibration,derangement,PROTOCOL
from evaluation.reranking import choose_lambda,evaluate
from generation.validate_caption import parse_json,FIELDS
from generation.runtime import run_requests,flatten


def valid_object(kind='L'):
    result={k:'uncertain' for k in FIELDS[kind]}
    result['local_description' if kind!='global' else 'global_description']='A narrow open bright band crosses the crop.'
    return result


@pytest.mark.parametrize('text',['[]','null','3','"a string"'])
def test_non_object_json_is_not_success(text):
    obj,ok,error=parse_json(text)
    assert not ok and obj=={} and error


def test_json_retry_uses_larger_configured_budget_and_valid_cache(tmp_path):
    class Engine:
        identity={'model':'fake-for-unit-test'}
        def __init__(self):self.limits=[]
        def generate(self,images,prompt,max_new_tokens):
            self.limits.append(max_new_tokens)
            return {'text':'{"local_description":"cut off' if len(self.limits)==1 else json.dumps(valid_object())}
    w=Engine();cfg={'max_new_tokens':768,'retry_max_new_tokens':1024,'max_retries':1}
    requests=[({'key':'k','kind':'L'},lambda:[Image.new('RGB',(10,10))],'neutral prompt')]
    path=tmp_path/'attempts.jsonl'
    result=run_requests(requests,w,path,cfg,load_config('evaluation'))
    assert w.limits==[768,1024] and result[0]['schema_success']
    attempts=[json.loads(s) for s in path.read_text().splitlines()]
    assert len(attempts)==2 and not attempts[0]['schema_success']
    assert attempts[0]['parsed']=={}  # no salvage masquerading as schema success
    run_requests(requests,w,path,cfg,load_config('evaluation'))
    assert len(w.limits)==2


def test_permanent_failure_is_not_retried_indefinitely(tmp_path):
    class Engine:
        identity={};calls=0
        def generate(self,*args,**kwargs):self.calls+=1;return {'text':'{}'}
    engine=Engine();cfg=dict(max_new_tokens=768,retry_max_new_tokens=1024,max_retries=1)
    requests=[({'key':'bad','kind':'L'},lambda:[],'prompt')]
    for _ in range(2):
        rows=run_requests(requests,engine,tmp_path/'raw.jsonl',cfg,load_config('evaluation'))
        assert not rows[0]['schema_success']
    assert engine.calls==2


def test_generation_cannot_overwrite_provenance_when_flattened():
    r=flatten(dict(key='true-key',protocol=PROTOCOL,parsed={'key':'forged','protocol':'legacy','local_description':'a band'}))
    assert r['key']=='true-key' and r['protocol']==PROTOCOL


@pytest.mark.parametrize('field,value',[('source_sha','changed'),('box',[1,0,10,10]),('rho',2),('model',{'revision':'b'}),('generation',{'tokens':1024}),('prompt','new'),('global_id','different'),('global_description','different')])
def test_every_input_change_invalidates_caption_identity(field,value):
    data=dict(image_id='i',proposal_id='p',box=[0,0,10,10],rho=1.5,source_sha='sha',model={'revision':'a'},prompt='neutral',generation={'tokens':768},global_id='g',global_description='a band')
    original=cache_key(**data);data[field]=value
    assert original!=cache_key(**data)


def test_expansion_is_not_automatically_clipping():
    im=Image.new('RGB',(100,100))
    assert checked_crop(im,[30,30,50,50],1.5)[2]==0
    assert checked_crop(im,[0,0,20,20],1.5)[2]==1
    with pytest.raises(ValueError):checked_crop(im,[200,200,210,210])


def test_legacy_or_failed_caption_tables_are_refused():
    with pytest.raises(ValueError):require_caption_table(pd.DataFrame({'local_description':['a band']}),'local_description')
    frame=pd.DataFrame(dict(protocol=[PROTOCOL],key=['k'],parse_success=[True],schema_success=[False],local_description=['a band']))
    with pytest.raises(ValueError):require_caption_table(frame,'local_description')


def test_budget_is_uniform_even_when_class_column_is_present():
    rows=[dict(evaluation_fold=0,image_id=i,patch_id=str(k),budget=2,rank=k+1,label=label) for i,label in [('a',1),('b',0)] for k in range(2)]
    frame=pd.DataFrame(rows);uniform_proposals(frame)
    frame['label']=1-frame.label;uniform_proposals(frame)
    with pytest.raises(ValueError):uniform_proposals(frame.iloc[:-1])


def test_lambda_is_selected_by_iou_hits_not_score_magnitude():
    def validation(lam):
        # Old code would choose lambda=0 because only its scores exceed .5.
        return pd.DataFrame(dict(is_positive=[1,0],top1_score=[100,90] if lam==0 else [-2,-3],
                                 best_iou=[.1 if lam==0 else .8,np.nan],**{'hit@.5':[int(lam>0),0]}))
    lam,threshold,objective=choose_lambda([0,.5],validation)
    assert lam==.5 and threshold==-2 and objective[0]==1


def test_train_calibration_does_not_center_each_test_image():
    c=Calibration().fit([0,2])
    assert np.allclose(c.transform([10,12]),[9,11])
    assert derangement(['a','b'])=={'a':'b','b':'a'}


def synthetic_fold(monkeypatch):
    import phase6_frozen_reranking as experiment
    from data.candidates import CandidateTable
    ids=['tr0','tr1','va0','va1','te0','te1'];parts=[];props=[]
    for iid in ids:
        for j in range(3):parts.append(dict(image_id=iid,patch_id=f'p{j}',xmin=j*20,ymin=0,xmax=j*20+10,ymax=10))
        for j in range(2):props.append(dict(evaluation_fold=0,image_id=iid,patch_id=f'p{j}',rank=j+1,budget=2))
    cand=CandidateTable(pd.DataFrame(parts),np.ones((18,2),np.float32))
    man=pd.DataFrame(dict(image_id=ids,outer_fold=[1,1,2,2,0,0],date_group=['tr']*2+['va']*2+['te']*2))
    data=SimpleNamespace(candidates=cand,man=man,inner={0:({'tr'},{'va'})},text_t=np.ones((2,2)))
    monkeypatch.setattr(experiment,'fold_scores',lambda *args:np.tile([3.,2.,1.],6))
    D={c:{(iid,f'p{j}'):float(j) for iid in ids for j in range(2)} for c in ['L','C','H','H9']}
    D['H9']={(0,iid,k):v for (iid,k),v in D['H9'].items()}
    return experiment.build_fold(data,pd.DataFrame(props),0,D,{i:0 for i in ids},0,lambda x:np.asarray(x)[:,0]),data


def test_undescribed_candidates_keep_identical_calibrated_d8(monkeypatch):
    (tr,va,te,pool,maps,cal),data=synthetic_fold(monkeypatch)
    before=maps(te,'H0',0,'B');after=maps(te,'H7',1,'B')
    for iid in te:
        unselected=set(data.candidates.rows(iid))-set(pool[iid])
        assert all(before[iid][row]==after[iid][row] for row in unselected)
    assert set(cal['training_images'])==set(tr) and not set(tr)&set(va+te)
    assert maps(te,'H10',1,'B')==before  # constant generic text cannot reward selection


def test_evaluation_uses_frozen_threshold_and_saves_candidate_identity():
    from data.candidates import CandidateTable
    cand=CandidateTable(pd.DataFrame([dict(image_id='neg',patch_id='p',xmin=0,ymin=0,xmax=10,ymax=10)]),np.ones((1,2)))
    result=evaluate(['neg'],cand,{'neg':{0:10}},gt={},threshold=2)
    assert result.predicted_positive.iloc[0] and result.selected_candidate_rows.iloc[0]=='0'
    # Recalibrating on test negatives would make this error disappear; evaluation does not.
    assert result.top1_score.iloc[0]==10


def test_gate_target_requires_actual_localization_gain():
    from phase7_reliability_fusion import training_target
    before=pd.DataFrame({'best_iou':[.8]})
    assert training_target(before,pd.DataFrame({'best_iou':[.2]}))==0
    assert training_target(before,pd.DataFrame({'best_iou':[.9]}))==1


def test_cv_requires_every_cell_and_three_seeds():
    from phase8_full_cv import completeness
    from phase6_frozen_reranking import METHODS
    rows=[dict(setting=s,method=m,fold=f,seed=seed) for seed in [0,1,2] for s in ['A','B'] for m in METHODS if s=='A' or m not in ['H2','H3','H4'] for f in range(5)]
    assert completeness(pd.DataFrame(rows))['complete_three_seed_study']
    assert not completeness(pd.DataFrame(rows[:-1]))['complete_three_seed_study']


def test_embedding_export_roundtrip_and_fold_specific_h9(tmp_path,monkeypatch):
    import phase5_embed_captions as encoder
    import phase6_frozen_reranking as reranker
    paths={name:tmp_path/name for name in ['out_global','out_patch','out_caption_emb','out_manifests']}
    for path in paths.values():path.mkdir()
    global_frame=pd.DataFrame([dict(image_id='i',global_description='An open band.',key='g',protocol=PROTOCOL,parse_success=True,schema_success=True)])
    global_frame.to_csv(paths['out_global']/'global_captions.csv',index=False)
    rows=[dict(image_id='i',proposal_id='p',condition=c,evaluation_fold=f,key=f'{c}{f}',protocol=PROTOCOL,parse_success=True,schema_success=True,local_description='A narrow bright band.') for c,f in [('L',-1),('C',-1),('H',-1),('H9',0),('H9',1)]]
    pd.DataFrame(rows).to_csv(paths['out_patch']/'patch_captions.csv',index=False)
    for kind in ['global','patch']:(paths['out_'+kind]/'completion.json').write_text('{"complete":true}')
    texts=pd.DataFrame(dict(text_id=['pos','neg'],description=['a returning band','a smooth band']))
    texts.to_csv(paths['out_manifests']/'text_manifest.csv',index=False)
    class FakeEncoder:
        def describe(self):return {'unit_test_fake':True}
        def encode_texts(self,texts):return np.tile(np.array([[1.,0.]],np.float32),(len(texts),1))
    monkeypatch.setattr(encoder,'ensure_dirs',lambda:paths)
    monkeypatch.setattr(encoder.EmbeddingWrapper,'get',lambda:FakeEncoder())
    encoder.main()
    # This must load without pickle; pandas object arrays previously broke readers.
    science=np.load(paths['out_caption_emb']/'science_emb.npz',allow_pickle=False)
    assert list(science['ids'])==['pos','neg']
    W,E,D,G,generic,margin=reranker.load_inputs(paths,SimpleNamespace(tman=texts,pos_cols=np.array([0]),neg_cols=np.array([1])))
    assert set(E['H9'])=={(0,'i','p'),(1,'i','p')}


def test_batched_generation_preserves_request_order_and_only_retries_failures(tmp_path):
    class Engine:
        identity={}
        def __init__(self):self.calls=[]
        def generate_many(self,items,max_new_tokens):
            self.calls.append(([prompt for _,prompt in items],max_new_tokens))
            return [{'text':'{}' if prompt=='retry' and max_new_tokens==768 else json.dumps(valid_object())} for _,prompt in items]
    engine=Engine();cfg=dict(max_new_tokens=768,retry_max_new_tokens=1024,max_retries=1,batch_size=3)
    requests=[(dict(key=str(j),kind='L'),lambda:[],prompt) for j,prompt in enumerate(['a','retry','b','c'])]
    rows=run_requests(requests,engine,tmp_path/'batch.jsonl',cfg,load_config('evaluation'))
    assert [r['key'] for r in rows]==['0','1','2','3'] and all(r['schema_success'] for r in rows)
    assert engine.calls[:2]==[(['a','retry','b'],768),(['c'],768)]
    assert engine.calls[2][0][0].startswith('retry\nFormatting retry:') and engine.calls[2][1]==1024
    assert rows[1]['retry_prompt_version']=='format_only_v1' and rows[1]['attempt_input_sha256']


def test_null_observations_are_preserved_as_unknown_but_description_is_required():
    from generation.validate_caption import validate
    obj=valid_object();obj['returning_structure']=None
    quality=validate(obj,'L',load_config('evaluation'))
    assert quality['schema_success'] and quality['null_fields']==['returning_structure']
    assert obj['returning_structure'] is None
    obj['local_description']=None
    assert not validate(obj,'L',load_config('evaluation'))['schema_success']
    obj=valid_object();del obj['winding_evidence']
    assert not validate(obj,'L',load_config('evaluation'))['schema_success']


def test_batch_oom_backoff_retains_every_input(tmp_path):
    class Engine:
        identity={}
        def generate_many(self,items,max_new_tokens):
            if len(items)>1:raise RuntimeError('CUDA out of memory')
            return [{'text':json.dumps(valid_object())}]
    cfg=dict(max_new_tokens=768,retry_max_new_tokens=1024,max_retries=1,batch_size=4)
    rows=run_requests([(dict(key=str(j),kind='L'),lambda:[],'p') for j in range(4)],Engine(),tmp_path/'oom.jsonl',cfg,load_config('evaluation'))
    assert len(rows)==4 and all(r['schema_success'] for r in rows)
