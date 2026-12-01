"""CPU-only launch gates. Durable receipts, never an empty sandbox PID list alone."""
from shared import *
import subprocess

def parent_ready(parent=None):
    parent=Path(parent) if parent else Path(read(ROOT/'protocol.json')['source_root'])
    reasons=[]
    receipts={'worker_exit.json':'worker_launcher_exit_code','audit_exit.json':'exit_code',
              'supervisor_exit.json':'exit_code','train_wrapper_exit.json':'exit_code'}
    for name,key in receipts.items():
        p=parent/'review'/name
        if not p.exists():reasons.append('PARENT_PENDING:'+name)
        elif read(p).get(key)!=0:reasons.append('PARENT_NONZERO:'+name)
    for name in ['integrity_audit.json','technical_visual_acceptance.json','completion_receipt.json']:
        p=parent/'review'/name
        if not p.exists():reasons.append('PARENT_PENDING:'+name)
        elif read(p).get('state') not in ['PASS','COMPLETE','COMPLETED','TECHNICAL_DELIVERY_COMPLETE']:
            reasons.append('PARENT_NOT_ACCEPTED:'+name)
    return {'ready':not reasons,'reasons':reasons,'parent':str(parent)}

def gpu_idle():
    try:
        r=subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader,nounits'],
             capture_output=True,text=True,timeout=20,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        assert r.returncode==0,r.stderr
        rows=[x.strip() for x in r.stdout.splitlines() if x.strip() and 'No running processes found' not in x]
        return {'ready':not rows,'compute_processes':rows,'evidence':'nvidia-smi plus mandatory durable parent receipts'}
    except Exception as e:return {'ready':False,'reason':'GPU_PROCESS_STATE_UNAVAILABLE','error':repr(e)}

def all_gates(check_gpu=False):
    p=read(ROOT/'protocol.json');result=parent_ready()
    if sha(Path(p['source_root'])/'binding.json')!=p['source_binding_sha256']:result['reasons'].append('PARENT_BINDING_CHANGED')
    parent=Path(p['source_root'])
    audit=parent/'review/integrity_audit.json'
    if audit.exists():
        a=read(audit)
        if a.get('binding_sha256')!=p['source_binding_sha256'] or a.get('unique_successful_updates')!=1200 or a.get('new_generations')!=92 or a.get('development_loss_forwards')!=92:
            result['reasons'].append('PARENT_AUDIT_PROVENANCE_OR_COUNTS_MISMATCH')
    for name in ['worker_exit.json','supervisor_exit.json','train_wrapper_exit.json']:
        f=parent/'review'/name
        if f.exists() and read(f).get('binding_sha256')!=p['source_binding_sha256']:result['reasons'].append('PARENT_EXIT_BINDING_MISMATCH:'+name)
    if not (ROOT/'binding.json').exists():result['reasons'].append('NEW_BINDING_MISSING')
    else:verify_binding(full=False)
    auth=ROOT/'review/authorization.json'
    if not auth.exists() or not read(auth).get('two_controls_1200_explicitly_confirmed'):result['reasons'].append('SCOPE_NOT_CONFIRMED')
    if check_gpu and not result['reasons']:
        result['GPU']=gpu_idle()
        if not result['GPU']['ready']:result['reasons'].append('GPU_NOT_CONFIRMED_IDLE')
    result['ready']=not result['reasons']
    return result

if __name__=='__main__':
    import sys
    if '--status' in sys.argv:print(json.dumps(status(),ensure_ascii=False))
    else:print(json.dumps(all_gates('--check-gpu' in sys.argv),ensure_ascii=False))
