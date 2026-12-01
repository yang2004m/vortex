from shared import *

def main():
    assert not (ROOT/'binding.json').exists()
    assert read(ROOT/'data/cpu_contract.json')['state']=='PASS'
    assert read(ROOT/'review/contract_tests.json')['state']=='PASS'
    entries={}
    for e in read(ROOT/'data/inherited_binding.json')['files']:
        key=str(Path(e['path']).resolve()).lower()
        if key in entries:assert entries[key]['sha256']==e['sha256']
        else:entries[key]=dict(e)
    own=[ROOT/'protocol.json',ROOT/'README_实验说明.md']
    for sub in ['code','web','deps','data']:
        own.extend(p for p in (ROOT/sub).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc')
    for p in own:
        entries[str(p.resolve()).lower()]={'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p),'role':'frozen_current_input'}
    for e in entries.values():
        assert Path(e['path']).stat().st_size==e['bytes'] and sha(e['path'])==e['sha256']
    put(ROOT/'binding.json',{'state':'FROZEN_BEFORE_ANY_GPU_FORWARD_OR_NEW_GENERATION','time':utc(),
        'files':sorted(entries.values(),key=lambda e:e['path'].lower()),'training_updates':0,
        'generations_before_freeze':0,'protocol_sha256':sha(ROOT/'protocol.json')})
    put(ROOT/'review/freeze_receipt.json',{'state':'PASS','time':utc(),'binding_sha256':sha(ROOT/'binding.json'),
        'files':len(entries),'gpu_forwards':0,'training_updates':0,'new_generations':0})
    print(json.dumps(read(ROOT/'review/freeze_receipt.json')),flush=True)

if __name__=='__main__':main()
