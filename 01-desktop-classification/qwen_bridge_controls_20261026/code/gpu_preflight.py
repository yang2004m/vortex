"""New GPU checks. Import runtime only after all parent/idle gates pass."""
from shared import *
import sys,traceback

def main():
    from gates import all_gates
    arm=sys.argv[1];p=read(ROOT/'protocol.json');gate=all_gates(True);assert gate['ready'],gate
    binding=verify_binding(True)
    assert arm in ['reference144']+p['arms']
    assert not (ROOT/'review/preflight'/f'{arm}.json').exists(),'No repeated preflight'
    import runtime as rt
    import torch
    from PIL import Image,ImageDraw
    model,proc,info=rt.load_model(arm);warm=rt.warm(model,proc)
    source=torch.load(ROOT/'review/source_initial.pt',map_location='cpu',weights_only=False)
    rt.rng_restore(source['rng'])
    image=Image.new('RGB',(440,440),(15,15,15));ImageDraw.Draw(image).rectangle([110,110,330,330],outline=(180,180,180),width=7)
    e=rt.prepare_images(proc,[image],'global','[[250,250,750,750]]');inp={k:v.cuda() for k,v in e['inputs'].items()}
    model.eval()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):logits=model(**inp,use_cache=False,logits_to_keep=1,return_dict=True).logits.float().cpu()
    assert torch.isfinite(logits).all()
    baseline=ROOT/'review/preflight/reference_logits.pt';frozen=rt.frozen_value_sha(model)
    folder=ROOT/'review/preflight'/arm;folder.mkdir(exist_ok=False)
    if arm=='reference144':
        assert not baseline.exists();torch.save(logits,baseline)
        result={'state':'PASS','arm':arm,'time':utc(),'binding_sha256':binding,'synthetic_optimizer_updates':0,
          'synthetic_forwards':3,'real_forwards':0,'generations':0,'frozen_numeric_sha256':frozen,
          'logits_sha256':sha(baseline),'model_info':info}
    else:
        reference=read(ROOT/'review/preflight/reference144.json');assert sha(baseline)==reference['logits_sha256']
        golden=torch.load(baseline,map_location='cpu',weights_only=True)
        assert torch.allclose(logits,golden,atol=1e-4,rtol=1e-5),'Initial function differs on synthetic probe'
        assert frozen==reference['frozen_numeric_sha256'],'Frozen numeric canonical digest differs'
        model.zero_grad(set_to_none=True);opt=rt.optimizer(model);scale=rt.scaler();rt.rng_restore(source['rng'])
        initial_sha=rt.state_sha(rt.adapter_state(model))
        initial=rt.checkpoint(folder/'initial.pt',model,opt,scale,arm,0,initial_sha,frozen)
        initial_rng=rt.rng_state();outcomes=[];times=[]
        for index in [1,2]:
            event('synthetic_update_start',arm=arm,fixture_step=index,replay=False)
            started=time.perf_counter();value=rt.update(model,opt,scale,[e]*4,{'phase':'preflight','arm':arm,'step':index})
            torch.cuda.synchronize();times.append(time.perf_counter()-started);outcomes.append(value)
            event('synthetic_update_complete',arm=arm,fixture_step=index,replay=False,seconds=times[-1])
            if index==1:step1=rt.checkpoint(folder/'step1.pt',model,opt,scale,arm,1,initial_sha,frozen)
        expected=rt.snapshot(model,opt,scale)
        saved=torch.load(ROOT/step1['path'],map_location='cpu',weights_only=False);rt.restore(model,opt,scale,saved)
        event('synthetic_update_start',arm=arm,fixture_step=2,replay=True)
        replay=rt.update(model,opt,scale,[e]*4,{'phase':'preflight','arm':arm,'step':2})
        event('synthetic_update_complete',arm=arm,fixture_step=2,replay=True)
        actual=rt.snapshot(model,opt,scale);assert rt.equal_tree(expected,actual),'Full synthetic next-step disk restore differs'
        assert rt.frozen_value_sha(model)==frozen
        torch.cuda.synchronize()
        result={'state':'PASS','arm':arm,'time':utc(),'binding_sha256':binding,'initial_record':initial,
           'initial_adapter_sha256':initial_sha,'frozen_numeric_sha256':frozen,'model_info':info,'warm':warm,
           'initial_function_probe':'Synthetic image, one final-token logit vector only, not real-image equivalence acceptance',
           'initial_logit_max_abs_diff':float((logits-golden).abs().max()),'source_language_rank8_copied_exactly':True,
           'synthetic_optimizer_updates':3,'synthetic_replay_updates':1,'synthetic_unique_updates':2,
           'synthetic_forwards':3+12,'real_forwards':0,'generations':0,'step_seconds':times,
           'peak_reserved_MiB':torch.cuda.max_memory_reserved()/2**20,'full_disk_next_step_replay':'PASS',
           'finite_gradients':True,'merger_gradient_checks':[o['merger_gradients'] for o in outcomes],
           'initial_RNG_preserved_in_checkpoint':True}
    dump(ROOT/'review/preflight'/f'{arm}.json',result,new=True)
    event('GPU_preflight_arm_PASS',arm=arm,synthetic_optimizer_updates=result['synthetic_optimizer_updates'])
    print(json.dumps({'state':'PASS','arm':arm,'synthetic_optimizer_updates':result['synthetic_optimizer_updates']}),flush=True)

if __name__=='__main__':
    try:main()
    except BaseException as e:
        dump(ROOT/'review'/f'preflight_failure_{os.getpid()}.json',{'time':utc(),'error':repr(e),'traceback':traceback.format_exc()},new=True)
        event('GPU_preflight_failed',error=repr(e));traceback.print_exc();sys.exit(1)
