"""One-time binding, called in the new production root only, prior to GPU work."""
from shared import *
import collections, sys


def main():
    assert not (ROOT/'binding.json').exists()
    p=read(ROOT/'protocol.json');assert ROOT.resolve()==Path(p['production_root']).resolve()
    for check in ['data_preparation','cpu_preflight','source_checks','browser_QA']:
        assert read(ROOT/'review'/f'{check}.json')['state']=='PASS',check
    old=Path(p['dependency_root']).parent;oldbinding=old/'binding.json'
    assert sha(oldbinding)=='bab14f7c9b8f4a322e0212ed635c6a09eb11cb5924ac45d82226d3d9956dd20b'
    entries={}
    for x in read(oldbinding)['files']:
        path=Path(x['path']);path=path if path.is_absolute() else old/path
        assert path.is_file() and path.stat().st_size==x['bytes'] and sha(path)==x['sha256'],str(path)
        entries[str(path.resolve())]={'path':str(path.resolve()),'bytes':x['bytes'],'sha256':x['sha256'],
             'role':'model_asset' if x['role']=='model_asset' else 'signed_external_dependency'}
    entries[str(oldbinding)]={'path':str(oldbinding),'bytes':oldbinding.stat().st_size,'sha256':sha(oldbinding),'role':'source_binding'}
    for folder in ['code','data','web']:
        for path in sorted((ROOT/folder).rglob('*')):
            if not path.is_file() or '__pycache__' in path.parts:continue
            rel=path.relative_to(ROOT).as_posix()
            entries[rel]={'path':rel,'bytes':path.stat().st_size,'sha256':sha(path),'role':'frozen_'+folder}
    for name in ['README.md','protocol.json','review/preflight_reuse.json','review/initial_state.pt','review/gpu_budget_anchor.json']:
        path=ROOT/name;entries[name]={'path':name,'bytes':path.stat().st_size,'sha256':sha(path),'role':'frozen_protocol'}
    dump(ROOT/'binding.json',{'time':utc(),'root':str(ROOT),'files':list(entries.values()),
          'immutable':'code/data/web/protocol/README and signed external sources; review extensions separately signed',
          'human_evaluation':'No automatic correctness scoring. Manual records are separate mutable data.'},new=True)
    digest=verify_binding(full=True)
    result={'state':'PASS','time':utc(),'binding_sha256':digest,'protocol_sha256':sha(ROOT/'protocol.json'),
            'files':len(entries),'roles':dict(collections.Counter(x['role'] for x in entries.values()))}
    dump(ROOT/'review/freeze_receipt.json',result,new=True);print(json.dumps(result))


if __name__=='__main__':main()
