"""Generate complete neutral global captions into the isolated v2 run."""
import argparse,sys
from pathlib import Path
from PIL import Image
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from hvrg_utils.common import ensure_dirs,load_config,save_csv,save_json,seed_everything
from hvrg_utils.protocol import cache_key,PROTOCOL,verify_image
from models.instruct_wrapper import InstructWrapper
from prompting.prompts import GLOBAL_PROMPT
from generation.runtime import run_requests,flatten

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--limit',type=int);args=ap.parse_args()
    p=ensure_dirs();cfg=load_config('qwen_instruct');seed_everything(20261115)
    man=pd.read_csv(p['out_manifests']/'region_manifest.csv',usecols=['image_id','original_image','image_sha256']).sort_values('image_id');total=len(man)
    if args.limit:man=man.head(args.limit)
    w=InstructWrapper(use_4bit=cfg['model']['quantization']=='4bit');requests=[]
    for _,r in man.iterrows():
        verify_image(r.original_image,r.image_sha256)
        key=cache_key(image_id=r.image_id,proposal_id='',box=[],rho=1,source_sha=r.image_sha256,model=w.identity,prompt=GLOBAL_PROMPT,generation=cfg['generation'])
        def images(path=r.original_image):
            with Image.open(path) as im:return [im.convert('RGB')]
        requests.append((dict(key=key,kind='global',image_id=r.image_id,global_id=key,source_sha=r.image_sha256,prompt_version='global_v2',prompt=GLOBAL_PROMPT),images,GLOBAL_PROMPT))
    rows=run_requests(requests,w,p['out_global']/'global_captions.jsonl',cfg['generation'],load_config('evaluation'))
    save_csv(p['out_global']/'global_captions.csv',[flatten(r) for r in rows])
    save_csv(p['out_global']/'global_captions_audit.csv',[{k:v for k,v in r.items() if k!='parsed'} for r in rows])
    save_json(p['out_global']/'completion.json',dict(protocol=PROTOCOL,expected=total,actual=len(rows),complete=len(rows)==total and all(r['schema_success'] and r['parse_success'] for r in rows)))
    print('GLOBAL_V2',len(rows),'valid',sum(r['schema_success'] and r['parse_success'] for r in rows))
if __name__=='__main__':main()
