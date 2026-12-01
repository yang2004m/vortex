"""Read-only recheck of frozen sources and delivered artifacts. No ML imports."""
import concurrent.futures
import hashlib
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
EXPECTED = 'd97ad16e689f00a4c6b92448c37eb0e26b8893cd5be0c873a27f4eee1aabc8ab'


def sha(p):
    h=hashlib.sha256()
    with pathlib.Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()


def read(name):
    return json.loads((ROOT/name).read_text(encoding='utf-8-sig'))


def main():
    assert sha(ROOT/'binding.json') == EXPECTED
    binding=read('binding.json')
    manifest=read('review/artifact_manifest.json')
    entries=[(pathlib.Path(x['path']),x['sha256']) for x in binding['files']]
    entries += [(ROOT/x['path'],x['sha256']) for x in manifest['files']]
    def check(pair):
        p,expected=pair
        if sha(p)!=expected:raise RuntimeError('SHA mismatch '+str(p))
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(check,entries))
    for name in ['numeric_audit','baseline_numeric_audit','cached_diagnostics','visual_acceptance']:
        assert read('review/'+name+'.json')['state']=='PASS'
    for name in ['worker_exit','audit_exit','supervisor_exit']:
        assert read('review/'+name+'.json')['exit_code']==0
    assert not read('results/engineering_decision.json')['qualifying']
    print(json.dumps({'state':'PASS','frozen_entries':len(binding['files']),
                      'artifact_entries':len(manifest['files']),'optimizer_updates':0,'generations':0}))


if __name__=='__main__':main()
