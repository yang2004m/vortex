"""CPU-only dry-run of actual reuse installation and remaining-arm selection."""
from pathlib import Path
from datetime import datetime
import os,shutil
os.environ['CUDA_VISIBLE_DEVICES']=''
from experiment import ROOT,CONFIG,read,write,sha
from continue_support import checked_preparation,install_reuse,LABELS,ORIGIN

def main():
    import torch
    p=checked_preparation();before=sha(ORIGIN/'failure.json')
    out=ROOT/'checks'/('CPU_continuation_dryrun_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir(parents=True)
    shutil.copy2(ORIGIN/'dataset_manifest.json',out/'dataset_manifest.json');write(out/'input_binding.json',{})
    install_reuse(out)
    all_labels=[f'{a}_{s}_{m}' for a in CONFIG['encoders'] for s in CONFIG['policies'] for m in CONFIG['lr_modes']]
    remaining=[label for label in all_labels if label not in p['reused_labels']]
    assert len(remaining)==6 and all(x not in remaining for x in LABELS)
    assert read(out/'qwen_uniform_plateau_reuse.json')['original_process_exit']['exit_code']==1
    assert read(out/'qwen_uniform_fixed_reuse.json')['original_process_exit']['exit_code']==0
    assert read(out/'qwen_uniform_plateau/summary.json')['updates']==900
    assert sha(ORIGIN/'failure.json')==before and not torch.cuda.is_initialized()
    write(out/'dryrun_receipt.json',{'status':'PASS','remaining_groups':remaining,'new_updates_if_user_launches':5400,
        'reused_prior_updates':1800,'original_failure_unchanged_sha256':before,
        'original_exit1_preserved':True,'installation_uses_actual_production_helper':True,
        'new_model_forwards':0,'new_optimization':0,'cuda_initialized':False})
    print('CPU CONTINUATION DRYRUN PASS '+str(out),flush=True)

if __name__=='__main__':main()
