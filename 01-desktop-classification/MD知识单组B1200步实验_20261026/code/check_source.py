from shared import *
import ast,random,tempfile,collections
from formats import first_json,decode_boxes
from view_server import ReviewStore,Conflict


def main():
    for f in (ROOT/'code').glob('*.py'):ast.parse(f.read_text(encoding='utf-8'))
    p=read(ROOT/'protocol.json');train=read(ROOT/'data/train.json')['records'];dev=read(ROOT/'data/development_labels.json')['records']
    tasks=read(ROOT/'data/tasks.json')['tasks'];plan=read(ROOT/'data/order.json')['updates'];refs=read(ROOT/'data/input_manifest.json')
    assert len(train)==len(tasks)==275 and len(dev)==46 and len(plan)==1200
    assert not {d for r in train for d in r['dates']} & {d for r in dev for d in r['dates']}
    assert [r['step'] for r in plan]==list(range(1,1201)) and all(len(r['tasks'])==4 for r in plan)
    assert {i for row in plan for i in row['tasks']}=={r['id'] for r in train}
    assert all(t['kind']=='global' and all(v=='' for v in t['aux_by_arm'].values()) for t in tasks)
    assert all(p['evaluation'][k] is False for k in ['automatic_F1','automatic_TP_FP_FN','automatic_accuracy_judgment'])
    assert p['training']['updates_each']==1200 and p['training']['auxiliary_loss_weight']==0.
    assert sha(ROOT/'data/source/knowledge.md')==p['knowledge_sha256']
    prompts=read(ROOT/'data/prompts.json');assert prompts['text_tokens']['B_knowledge']==prompts['text_tokens']['C_unrelated_length_control']==748
    assert prompts['prompts']['B_knowledge'].count((ROOT/'data/source/knowledge.md').read_bytes().decode('utf-8-sig'))==1
    for arm,records in refs['arms'].items():
        assert len(records)==275 and all(not r['auxiliary_present'] and len(r['spans'])==1 for r in records)
    assert len(refs['development'])==46
    for raw in ['{}','[[true,0,8,8]]','[[0,0,0,4]]','[[0,0,1001,4]]','[[0,0,NaN,4]]']:
        assert not decode_boxes(raw,440,440)['schema_ok']
    assert decode_boxes('[]',440,440)['schema_ok'] and first_json('[[0,0,10,10]] trailing')[1]
    rng=random.Random(26)
    for i in range(100):
        x,y=rng.randrange(900),rng.randrange(900);a,b=rng.randrange(x+1,1001),rng.randrange(y+1,1001)
        got=decode_boxes(json.dumps([[x,y,a,b]]),440,440)['boxes'][0]
        assert all(abs(u-v)<1e-9 for u,v in zip(got,[.44*x,.44*y,.44*a,.44*b]))
    with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as folder:
        store=ReviewStore(Path(folder)/'qa.sqlite3');v={'labels':{'0':'uncertain'},'note':'fixture'}
        assert store.load('test')['revision']==0
        assert store.save('test',0,'fixture01',v)['revision']==1
        assert store.save('test',0,'fixture01',v)['idempotent']
        try:store.save('test',0,'fixture02',v)
        except Conflict:pass
        else:raise AssertionError('Accepted stale revision')
        store.save('test',1,'fixture02',{'labels':{'0':'correct'},'note':'revised'})
        assert len(store.export())==2 and store.export()[0]['value']==v
    gallery=[]
    for r in dev[:2]:
        item={k:v for k,v in r.items() if k!='boxes'}|{'legacy_reference_boxes':r['boxes'],'predictions':{}}
        for step in [0,1200]:
            for arm in p['arms']:
                raw='[]' if arm=='C_unrelated_length_control' else '[[100,100,400,400],[500,400,800,700]]'
                item['predictions'][f'{step}:{arm}']={'output_path':'isolated_UI_fixture','output_sha256':hashlib.sha256(f'{step}:{arm}'.encode()).hexdigest(),
                    'raw_output':raw,'parsed':decode_boxes(raw,r['width'],r['height']),'generated_tokens':0}
        gallery.append(item)
    dump(ROOT/'review/qa/gallery.json',{'fabricated_UI_fixture':True,'records':gallery})
    receipt={'state':'PASS','time':utc(),'paired1200_steps':True,'source_train':275,'source_development':46,
        'coordinate_and_parser_fixtures':105,'review_store_fixtures':5,'no_process_or_reason_supervision':True,
        'automatic_correctness_scoring':False,'real_model_forwards':0,'optimizer_updates':0,'generation_calls':0}
    dump(ROOT/'review/source_checks.json',receipt,new=True);print(json.dumps(receipt))


if __name__=='__main__':main()
