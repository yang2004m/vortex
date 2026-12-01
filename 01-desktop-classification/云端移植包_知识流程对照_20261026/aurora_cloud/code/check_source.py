"""CPU-only data, evaluation contract, parser and append-only review fixtures."""
from shared import *
import ast, collections, random, sqlite3, tempfile
from formats import first_json, decode_boxes
from view_server import ReviewStore, Conflict


def main():
    for file in (ROOT/'code').glob('*.py'):ast.parse(file.read_text(encoding='utf-8'),filename=str(file))
    p=read(ROOT/'protocol.json');tasks=read(ROOT/'data/tasks.json')['tasks'];order=read(ROOT/'data/order.json')['updates']
    train=read(ROOT/'data/train.json')['records'];dev=read(ROOT/'data/development_inputs.json')['records']
    assert len(train)==275 and len(dev)==46 and all('boxes' not in r for r in dev)
    assert not {d for r in train for d in r['dates']} & {d for r in dev for d in r['dates']}
    byid={t['task_id']:t for t in tasks};assert len(byid)==314
    assert collections.Counter(t['kind'] for t in tasks)=={'global':265,'region':49}
    assert collections.Counter(t['label'] for t in tasks if t['kind']=='region')=={'target':27,'non_target':22}
    assert len({t['image_id'] for t in tasks})==274
    for t in tasks:
        assert t['aux_by_arm']['K0']=='' and t['aux_by_arm']['K1']==p['shared_template']
        assert t['aux_by_arm']['K2']==t['manual_aux']
        if t['kind']=='region' and t['reason_missing']:assert not t['manual_reason'].strip() and '主要依据：' not in t['manual_aux']
    assert [r['step'] for r in order]==list(range(1,1201))
    for r in order:assert [byid[t]['kind'] for t in r['tasks']]==['global','global','global','region']
    manifest=read(ROOT/'data/input_manifest.json')
    for arm in p['arms']:assert len(manifest['arms'][arm])==314
    maps={a:{x['task_id']:x for x in manifest['arms'][a]} for a in p['arms']}
    for ident in byid:
        first=maps['K0'][ident]
        for arm in p['arms']:
            r=maps[arm][ident]
            assert r['main_prefix_sha256']==first['main_prefix_sha256'] and r['primary_target']==first['primary_target']
            assert r['knowledge_sha256']==p['knowledge_sha256'] and r['knowledge_included_once']
            assert r['input_tokens']<=2600
        assert not first['auxiliary_present'] and len(first['spans'])==1
    assert sha(ROOT/'data/source/knowledge.md')==p['knowledge_sha256']
    assert all(p['evaluation'][k] is False for k in ['automatic_F1','automatic_TP_FP_FN','automatic_accuracy_judgment'])
    assert first_json(' [[0,0,1000,1000]] trailing')[1] and not first_json('```json\n[]')[1]
    assert decode_boxes('[]',640,480)['schema_ok']
    for raw in ['{}','[[true,0,8,8]]','[[0,0,0,4]]','[[0,0,1001,4]]','[[0,0,NaN,4]]']:
        assert not decode_boxes(raw,640,480)['schema_ok']
    rng=random.Random(26)
    for i in range(100):
        x1,y1=rng.randrange(999),rng.randrange(999);x2,y2=rng.randrange(x1+1,1001),rng.randrange(y1+1,1001)
        got=decode_boxes(json.dumps([[x1,y1,x2,y2]]),640,480)['boxes'][0]
        assert all(abs(a-b)<1e-9 for a,b in zip(got,[.64*x1,.48*y1,.64*x2,.48*y2]))
    with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as folder:
        store=ReviewStore(Path(folder)/'reviews.sqlite3');assert store.load('case')['revision']==0
        value={'labels':{'0':'uncertain'},'note':'fixture'}
        assert store.save('case',0,'fixture-1',value)['revision']==1
        assert store.save('case',0,'fixture-1',value)['idempotent']
        try:store.save('case',0,'fixture-2',value)
        except Conflict:pass
        else:raise AssertionError('Stale revision accepted')
        try:store.save('case',1,'fixture-1',{'labels':{}})
        except Conflict:pass
        else:raise AssertionError('Request id mutated')
        store.save('case',1,'fixture-2',{'labels':{'0':'correct'},'note':'revised'})
        assert len(store.export())==2 and store.export()[0]['value']==value
    # Browser fixture is visibly artificial and uses a separate append-only QA database.
    qa=[]
    labels=read(ROOT/'data/development_labels.json')['records']
    for r in labels[:2]:
        r={k:v for k,v in r.items() if k!='boxes'}|{'legacy_reference_boxes':r['boxes'],'predictions':{}}
        for stage,arm in [(0,'BASE')]+[(s,a) for s in [600,1200] for a in p['arms']]:
            raw='[[100,100,400,400],[500,400,800,700]]' if arm!='K2' else '[]'
            r['predictions'][f'{stage}:{arm}']={'output_sha256':hashlib.sha256(f'UI fixture {stage}:{arm}'.encode()).hexdigest(),
                'output_path':'UI_fixture_only','raw_output':raw,'parsed':decode_boxes(raw,r['width'],r['height']),
                'generated_tokens':0}
        qa.append(r)
    dump(ROOT/'review/qa/gallery.json',{'fabricated_UI_fixture':True,'records':qa})
    receipt={'state':'PASS','time':utc(),'CPU_only':True,'model_forwards':0,'real_updates':0,'generation_calls':0,
        'paired_schedule_1200':True,'main_prefix_equal':True,'knowledge_untruncated':True,'no_automatic_correctness_scoring':True,
        'parser_fixtures':105,'append_only_review_fixtures':5,'QA_state_isolated':True}
    dump(ROOT/'review/source_checks.json',receipt)
    print(json.dumps(receipt))


if __name__=='__main__':main()
