from runtime import *


def main():
    proc = processor()
    train = read(ROOT/'data/train.json')['records']
    records = {r['id']:r for r in train}
    tasks = read(ROOT/'data/tasks.json')['tasks']
    byid = {t['task_id']:t for t in tasks}
    order = read(ROOT/'data/order.json')['updates']
    assert len(order)==1200 and all(len(o['tasks'])==4 for o in order)
    assert set(x for o in order for x in o['tasks']) == set(byid)
    assert all([byid[t]['kind'] for t in o['tasks']] == ['global','global','global','region'] for o in order)
    arms = {}
    maxima = {}
    for arm in P['arms']:
        rows = []
        for task in tasks:
            e = prepare_task(proc,task,records,arm)
            meta = dict(e['metadata'], task_id=task['task_id'], image_id=task['image_id'], kind=task['kind'])
            if arm=='K0':
                assert not meta['auxiliary_present'] and len(meta['spans'])==1
            rows.append(meta)
        arms[arm] = rows
        maxima[arm] = max(rows,key=lambda r:r['input_tokens'])
        print(json.dumps({'event':'CPU_inputs_verified','arm':arm,'tasks':len(rows),'max_tokens':maxima[arm]['input_tokens']}),flush=True)
    ref = {t['task_id']:t for t in arms['K0']}
    for arm in ['K1','K2']:
        for e in arms[arm]:
            a = ref[e['task_id']]
            assert e['main_prefix_sha256']==a['main_prefix_sha256']
            assert e['primary_target']==a['primary_target']
            assert e['spans'][0]==a['spans'][0]
            assert e['prompt_sha256']==a['prompt_sha256']
    dev = read(ROOT/'data/development_labels.json')['records']
    dev_inputs = read(ROOT/'data/development_inputs.json')['records']
    assert all('boxes' not in r for r in dev_inputs)
    assert not {d for r in train for d in r['dates']} & {d for r in dev for d in r['dates']}
    development = []
    for r in dev:
        task={'kind':'global','image_id':r['id'],'task_id':r['id'],
              'primary_target':json.dumps(sorted([[round(b[0]*1000/r['width']),round(b[1]*1000/r['height']),
                                                   round(b[2]*1000/r['width']),round(b[3]*1000/r['height'])] for b in r['boxes']]),separators=(',',':')),
              'aux_by_arm':{'K0':''}}
        record={r['id']:r}
        supervised=prepare_task(proc,task,record,'K0')
        plain=prepare_task(proc,task,record,'K0',False)
        assert supervised['inputs']['input_ids'][:,:plain['inputs']['input_ids'].shape[1]].equal(plain['inputs']['input_ids'])
        development.append({'id':r['id'],'generation':plain['metadata'],'loss':supervised['metadata']})
    assert read(ROOT/'data/input_manifest.json') == {'arms':arms,'development':development}, 'Cloud CPU inputs differ from frozen source; stop, do not silently rebaseline'
    dump(ROOT/'review/cpu_preflight.json',{'state':'PASS','time':utc(),'tasks_per_arm':len(tasks),
        'verified_examples':len(tasks)*3+len(development)*2,'maxima':maxima,
        'all_three_primary_prefixes_targets_and_spans_identical':True,
        'K0_never_teacher_forced_with_auxiliary':True,'complete_knowledge_in_every_input':True,
        'no_truncation':True,'no_real_model_forwards':True,'optimizer_updates':0},new=True)
    print(json.dumps({'state':'CPU_PREFLIGHT_PASS','tasks':len(tasks),'max_tokens':max(x['input_tokens'] for x in maxima.values())}),flush=True)


if __name__=='__main__':
    main()
