"""Discarded technical fixture only; never resumed as formal training."""
import argparse,collections,gc,time,traceback
from pathlib import Path
import numpy as np,torch
from protocol import rows,write,utc,seed
from online import Online
from train_worker import Model,update

def main(out):
    out=Path(out);out.mkdir(exist_ok=False);counts=collections.Counter();results=[];started=time.time()
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    cases=[(c,'adapt' if c['id']=='U8' else 'source',1 if c['id']=='U8' else 3) for c in rows() if c['seed']==26]
    cases +=[(c,'adapt' if c['id']=='U7' else 'source',1 if c['id']=='U7' else 3) for c in rows() if c['seed']==26 and c['id'] in ('U7','U8')]
    try:
        for number,(c,phase,epoch) in enumerate(cases):
            seed(c['seed']);net=Model(c['task'],c['seed']).cuda();bank=Online(c,counts);torch.cuda.reset_peak_memory_stats()
            st=bank.ids('synthetic','train');rt=bank.ids('real','train')
            syn=np.array([next(int(i) for i in st if int(bank.targets['labels'][i])==y) for y in (0,1)])
            real=np.array([next(int(i) for i in rt if int(bank.targets['labels'][i])==y) for y in (0,1)])
            if number==0:
                bank.vision.half().eval();ims=bank.images(syn)
                counts['encoder_images_started']+=2
                expected=bank.enc.encode(ims);counts['encoder_images_completed']+=2
                counts['encoder_images_started']+=2
                with torch.inference_mode():
                    x,grid=bank.packed(syn);actual=bank.vision(x.half(),grid)[0].reshape(2,14,14,2560).permute(0,3,1,2).float()
                counts['encoder_images_completed']+=2;difference=float((expected-actual).abs().max());assert difference<=1e-5
                write(out/'frozen_path_parity.json',dict(status='PASS',same_fp16_max_abs_difference=difference,images_per_route=2))
                del expected,actual;bank.vision.float()
            bank.phase(phase,epoch);before=bank.fingerprint(False);frozen=bank.fingerprint(True)
            opt=torch.optim.AdamW([dict(params=[p for p in net.parameters() if p.requires_grad],initial_lr=1e-4,lr=1e-4,name='task')]+bank.groups(),weight_decay=1e-4)
            torch.cuda.synchronize();t=time.time()
            for _ in range(2):
                loss,ng=update(net,bank,opt,syn if phase=='source' else real,'source' if phase=='source' else 'real',None if phase=='source' else syn)
                counts['discarded_optimizer_updates']+=1;assert bool(ng)==bank.train_vision
            torch.cuda.synchronize();seconds=(time.time()-t)/2
            allow=set(bank.allowed)
            with_grad=[n for n,p in bank.vision.named_parameters() if p.grad is not None and bool(torch.count_nonzero(p.grad))]
            assert set(with_grad)<=allow
            if bank.train_vision:assert set(with_grad)==allow,('Allowed parameters without nonzero gradient',sorted(allow-set(with_grad)))
            after=bank.fingerprint(False);assert (after!=before)==bank.train_vision;assert bank.fingerprint(True)==frozen
            result=dict(id=c['id'],phase=phase,epoch=epoch,status='PASS',encoder_active=bank.train_vision,
                encoder_parameters=sum(p.numel() for n,p in bank.vision.named_parameters() if n in allow),encoder_allowlist=bank.allowed,
                nonzero_gradient_parameters=with_grad,allowed_before_sha256=before,allowed_after_sha256=after,frozen_sha256=frozen,
                two_image_effective_update_seconds=seconds,peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated())
            results.append(result);write(out/f'{number:02d}_{c["id"]}_{phase}.json',result)
            print(f"GPU CHECK {c['id']} {phase}: PASS; seconds/update={seconds:.3f}; peak={result['peak_cuda_allocated_bytes']/1024**3:.2f}GiB",flush=True)
            del net,bank,opt;gc.collect();torch.cuda.empty_cache()
        assert counts['encoder_images_started']==counts['encoder_images_completed'] and counts['head_images_started']==counts['head_images_completed']
        write(out/'receipt.json',dict(status='PASS',utc=utc(),cases=results,counts=dict(counts),seconds=time.time()-started,
            formal_optimizer_updates=0,all_fixture_updates_discarded=True,automatic_retry=False))
    except BaseException:
        write(out/'failure.json',dict(utc=utc(),traceback=traceback.format_exc(),completed_cases=results,counts=dict(counts),automatic_retry=False));raise
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();main(a.out)
