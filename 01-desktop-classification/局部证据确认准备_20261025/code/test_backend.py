"""Meaningful validation/persistence checks in an explicitly separate fixture database."""
import copy
import datetime
import json
import pathlib
import uuid
from server import Store,validate,annotator

ROOT=pathlib.Path(__file__).resolve().parents[1]


def main():
    out=ROOT/'review'/('backend_fixture_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))
    store=Store(out)
    assert not store.latest('qa')
    schema={'version':'fixture-v1','claims':[{'id':x} for x in ['bend','trace','blob']]}
    cases={'QA':{'case_id':'QA','focus_box':[100,100,300,300]}}
    data=dict(case_id='QA',annotator='qa',schema_version='fixture-v1',expected_revision=0,request_id=str(uuid.uuid4()),
              payload=dict(target_presence='uncertain',note='Synthetic fixture, not a human label',answers={
                  'bend':dict(label='supports',evidence=dict(kind='box',box=[110,120,150,160]),comment=''),
                  'trace':dict(label='refutes',evidence=dict(kind='entire_focus'),comment=''),
                  'blob':dict(label='unclear',evidence=None,comment='')}))
    checks=[]
    def reject(name,mutate):
        bad=copy.deepcopy(data);mutate(bad)
        try:validate(bad,cases,schema)
        except (ValueError,TypeError):checks.append(name);return
        raise AssertionError('Accepted invalid fixture '+name)
    reject('no_target_answer',lambda d:d['payload'].update(target_presence=None))
    reject('missing_claim',lambda d:d['payload']['answers'].pop('blob'))
    reject('missing_evidence',lambda d:d['payload']['answers']['bend'].update(evidence=None))
    reject('unknown_label',lambda d:d['payload']['answers']['bend'].update(label='auto_true'))
    reject('outside_focus',lambda d:d['payload']['answers']['bend']['evidence'].update(box=[0,0,440,440]))
    reject('nonfinite_coordinate',lambda d:d['payload']['answers']['bend']['evidence'].update(box=[110,120,float('nan'),160]))
    reject('tiny_box',lambda d:d['payload']['answers']['bend']['evidence'].update(box=[110,120,111,121]))
    reject('wording_needs_comment',lambda d:d['payload']['answers']['blob'].update(label='wording_issue'))
    reject('uncertainty_not_localized_as_truth',lambda d:d['payload']['answers']['blob'].update(evidence={'kind':'entire_focus'}))
    reject('wrong_schema',lambda d:d.update(schema_version='another-schema'))
    reject('unknown_case',lambda d:d.update(case_id='unknown'))
    case,payload=validate(data,cases,schema)
    x=store.save('QA','qa',payload,0,data['request_id']);assert x['revision']==1
    y=store.save('QA','qa',payload,0,data['request_id']);assert y['revision']==1 and y['idempotent']
    try:store.save('QA','qa',payload,0,str(uuid.uuid4()))
    except RuntimeError:checks.append('optimistic_concurrency')
    else:raise AssertionError('Stale save accepted')
    altered=copy.deepcopy(payload);altered['note']='Edited fixture, previous version retained'
    try:store.save('QA','qa',altered,1,data['request_id'])
    except ValueError:checks.append('request_id_content_collision')
    else:raise AssertionError('Collision accepted')
    assert store.save('QA','qa',altered,1,str(uuid.uuid4()))['revision']==2
    reopened=Store(out);assert reopened.latest('qa')['QA']['payload']['note']==altered['note']
    assert len(reopened.all_rows('qa'))==2 and not reopened.latest('another_annotator')
    checks += ['reopen_persistence','append_only_revisions','annotator_separation','idempotent_retry']
    result=dict(state='PASS',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),checks=checks,
                fixture_db=str(out/'annotations.sqlite3'),fixture_only=True,production_annotations_written=0,
                model_forwards=0,optimizer_updates=0,generations=0)
    with (ROOT/'review/backend_test_receipt.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print(json.dumps(result))


if __name__=='__main__':main()
