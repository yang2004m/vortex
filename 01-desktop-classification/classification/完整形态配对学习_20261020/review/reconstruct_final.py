"""Read-only reconstruction and optional repeat of one already specified OOF image."""
import argparse,sys
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).absolute().parent.parent;sys.path.insert(0,str(ROOT/'code'))
from study import *

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fold',type=int,choices=range(3),required=True)
    parser.add_argument('--seed',type=int,choices=SEEDS,required=True)
    parser.add_argument('--image-id',help='Only an existing historical OOF id in this fold; not a deployment ensemble.')
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu');args=parser.parse_args()
    assert read(ROOT/'results/launcher_exit.json')['exit_code']==0
    verify_binding();torch.set_num_threads(4)
    final=next(r for r in read(ROOT/'results/summary.json')['finals'] if r['fold']==args.fold and r['seed']==args.seed);verify(final)
    saved=torch.load(final['path'],map_location='cpu',weights_only=False)
    model=base.new_model(torch.device(args.device));strict_reconstruct(model,saved);model.eval()
    result=dict(final=final,checkpoint_format=saved['checkpoint_format'],reconstructed_complete_state_sha256=base.model_state_hash(model),strict=True,source_sha256=base.SOURCE_SHA)
    if args.image_id:
        rec=next(r for r in records() if r['id']==args.image_id);assert rec['fold']==args.fold
        with torch.inference_mode():pred=detector.decode(model(base.record_image(rec,448).unsqueeze(0).to(args.device)),448)[0]
        result['predictions_native']=base.original_predictions(pred,rec['width'],rec['height'],448)
        result['scope']=SCOPE
    print(json.dumps(result,ensure_ascii=False),flush=True)
