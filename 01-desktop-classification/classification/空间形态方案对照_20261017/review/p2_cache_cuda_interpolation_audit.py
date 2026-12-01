"""Only after explicit GPU release: reproduce frozen CUDA interpolation for every NPZ.
No model load, inference, training, evaluator import, or mutation of results.
Run D:\CodexEnvs\classification\python.exe -B review/p2_cache_cuda_interpolation_audit.py
"""
from __future__ import annotations
import hashlib,json,sys,time,traceback
from collections import Counter
from pathlib import Path
import numpy as np
import torch
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
MAPS=('M0_SAF_only','M1_SA_x_SAF','M2_PSA_only','M3_PSA_x_SAF')
COUNTS=Counter(); FAILURES=[]; EVIDENCE=[]; DEDUP={}
START=time.time()
LOG=(ROOT/'review/p2_cache_cuda_interpolation_audit.log').open('w',encoding='utf-8')

def log(s):
    print(s,flush=True); LOG.write(str(s)+'\n'); LOG.flush()

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for c in iter(lambda:f.read(1024*1024),b''): h.update(c)
    return h.hexdigest()

def ash(a):
    a=np.ascontiguousarray(a); h=hashlib.sha256()
    h.update(str(a.dtype).encode('ascii')); h.update(str(a.shape).encode('ascii')); h.update(a.tobytes())
    return h.hexdigest()

def check(ok,kind,context,evidence=None):
    COUNTS[kind]+=1
    if not ok:
        row=dict(check=kind,context=str(context),evidence=evidence)
        FAILURES.append(row); log('FAIL '+json.dumps(row,ensure_ascii=False))

def main():
    check(torch.cuda.is_available(),'cuda_available','cuda:0')
    if not torch.cuda.is_available(): return
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    log('CUDA interpolation exact verification started '+time.strftime('%Y-%m-%d %H:%M:%S'))
    log('GPU '+torch.cuda.get_device_name(0)+' torch '+str(torch.__version__))
    for rp in sorted((ROOT/'results/evaluation').rglob('result.json')):
        directory=rp.parent
        identity=json.loads((directory/'identity.json').read_text(encoding='utf-8-sig'))
        check(identity['torch_version']==str(torch.__version__) and identity['device']=='cuda:0','original_runtime_match',directory)
        total=0
        for kind in ('localization','strong_arc_negatives'):
            index=json.loads((directory/kind/'cache_index.json').read_text(encoding='utf-8-sig'))
            for identifier,row in index.items():
                p=directory/kind/'cache'/(identifier+'.npz')
                digest=sha(p)
                check(digest==row['npz_sha256'],'input_npz_sha',p)
                with np.load(p,allow_pickle=False) as z:
                    for name in MAPS:
                        native=z['native__'+name]; saved=z['resized__'+name]; normalized=z['normalized__'+name]
                        native_sha=ash(native)
                        if native_sha not in DEDUP:
                            # Frozen _legacy_map_resize inference path, original CUDA F.interpolate.
                            with torch.inference_mode():
                                out=torch.nn.functional.interpolate(torch.from_numpy(native)[None,None].to('cuda:0'),size=(440,440),mode='bilinear',align_corners=False)[0,0].float().cpu().numpy()
                            low,high=float(out.min()),float(out.max())
                            no=np.zeros_like(out) if high<=low else (out-low)/(high-low)
                            DEDUP[native_sha]=(ash(out),ash(no))
                            COUNTS['unique_cuda_resize_operations']+=1
                        out_sha,norm_sha=DEDUP[native_sha]
                        ok=out_sha==ash(saved) and norm_sha==ash(normalized)
                        check(ok,'cuda_resize_and_normalization_bitwise',str(p)+':'+name)
                        if not ok:
                            with torch.inference_mode():
                                out=torch.nn.functional.interpolate(torch.from_numpy(native)[None,None].to('cuda:0'),size=(440,440),mode='bilinear',align_corners=False)[0,0].float().cpu().numpy()
                            low,high=float(out.min()),float(out.max()); no=np.zeros_like(out) if high<=low else (out-low)/(high-low)
                            delta=np.abs(out-saved); pos=np.unravel_index(int(delta.argmax()),delta.shape)
                            crossings=np.argwhere((no>=.2)!=(normalized>=.2))
                            EVIDENCE.append(dict(path=str(p),npz_sha256=digest,map=name,native_sha256=native_sha,
                                expected_resized_sha256=ash(saved),actual_cuda_resized_sha256=out_sha,
                                expected_normalized_sha256=ash(normalized),actual_cuda_normalized_sha256=norm_sha,
                                max_absolute_difference=float(delta.max()),max_difference_yx=list(map(int,pos)),
                                threshold_crossings=[dict(y=int(y),x=int(x),saved=float(normalized[y,x]),cuda=float(no[y,x])) for y,x in crossings]))
                        total+=1
                COUNTS['npz_images_checked']+=1
        COUNTS['evaluation_directories_checked']+=1
        log('PASS '+str(directory.relative_to(ROOT))+' maps='+str(total))
    check(COUNTS['evaluation_directories_checked']==23,'evaluation_directory_count','23')
    torch.cuda.synchronize(); torch.cuda.empty_cache()

try: main()
except Exception: check(False,'unhandled_exception','CUDA interpolation audit',traceback.format_exc())
out=dict(status='FAIL' if FAILURES else 'PASS',reviewer='independent p2_cache_audit agent',
    device='cuda:0 only after training audit explicitly released GPU',python=sys.executable,
    torch_version=str(torch.__version__),gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    started_unix=START,elapsed_seconds=time.time()-START,script=str(Path(__file__).resolve()),script_sha256=sha(__file__),
    checks=dict(COUNTS),check_count=sum(COUNTS.values()),failure_count=len(FAILURES),failures=FAILURES,differences=EVIDENCE,
    method='Every NPZ is SHA checked against index; all four float32 native arrays reproduce original CUDA F.interpolate bilinear align_corners=False 440x440 and exact original NumPy float32 per-image minmax. Equal native arrays deduplicated by SHA; every cached resized/normalized SHA compared bitwise. No model load or inference; no tolerance.',
    interpretation='PASS resolves CPU/GPU interpolation rounding noted by p2_cache_audit.json, using frozen original GPU numerical path; threshold >=.2 and IoU>.5 unchanged.')
(ROOT/'review/p2_cache_cuda_interpolation_audit.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
log('FINAL '+out['status']+' checks='+str(out['check_count'])+' failures='+str(len(FAILURES)))
LOG.close()
sys.exit(1 if FAILURES else 0)
