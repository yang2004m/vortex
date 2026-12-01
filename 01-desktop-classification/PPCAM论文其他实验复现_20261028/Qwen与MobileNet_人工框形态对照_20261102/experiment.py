"""Sequential frozen-feature comparison. This script never opens real training data."""
from pathlib import Path
import argparse
import csv
import math
import random
import time
import os
import hashlib
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from common import ROOT, Budget, read, write, sha, append, utc
from models import MobileEncoder, QwenEncoder, LocalizationHead, loss_function, decode
from metrics import evaluate, select_threshold

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True,warn_only=True)
    torch.set_num_threads(4)

def get_device():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required for this bounded profile; CPU training is not silently substituted')
    return torch.device('cuda:0')

def cache_features(run,arm,c,rows):
    device=get_device()
    out=run/arm
    out.mkdir(exist_ok=False)
    (out/'features').mkdir()
    budget=Budget(run,c)
    seed_all(c['seed'])
    model=MobileEncoder(device,ROOT/'assets') if arm=='mobilenet' else QwenEncoder(c['qwen_model_path'],device)
    write(out/'encoder_receipt.json',model.receipt)
    torch.cuda.reset_peak_memory_stats()
    count=0
    for row in rows:
        budget.check()
        image_path=run/'dataset'/row['image']
        assert sha(image_path)==row['image_sha256']
        with Image.open(image_path) as im:
            feature=model.encode([im],c['image_size'])
        assert feature.shape==(1,model.channels,c['grid_size'],c['grid_size'])
        assert torch.isfinite(feature).all()
        a=feature[0].cpu().numpy().astype('float16')
        np.save(out/'features'/f"{row['id']}.npy",a,allow_pickle=False)
        count+=1
        if count%16==0 or count==len(rows):
            print(f'{arm}: frozen feature extraction {count}/{len(rows)}',flush=True)
            append(run/'journal.jsonl',{'event':'frozen_feature_progress','arm':arm,'forward_images':count,'optimization_updates':0})
    write(out/'feature_receipt.json',{'encoder':model.receipt,'manifest_sha256':sha(run/'dataset/manifest.json'),
        'forward_images':count,'optimization_updates':0,'channels':model.channels,
        'grid_size':c['grid_size'],'dtype':'float16','peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(),
        'sha256_by_image':{row['id']:sha(out/'features'/f"{row['id']}.npy") for row in rows}})
    channels=model.channels
    del model
    torch.cuda.empty_cache()
    return channels

def batch_features(out,rows,device):
    a=np.stack([np.load(out/'features'/f"{r['id']}.npy",allow_pickle=False) for r in rows])
    return torch.from_numpy(a).to(device=device,dtype=torch.float32)

@torch.no_grad()
def predict(head,out,rows,c,device):
    head.eval()
    result=[]
    for start in range(0,len(rows),c['batch_size']):
        batch=rows[start:start+c['batch_size']]
        obj,box=head(batch_features(out,batch,device))
        predictions=decode(obj,box)
        for r,p in zip(batch,predictions):
            result.append({'id':r['id'],'image':r['image'],'group_id':r['group_id'],'split':r['split'],
                'family':r['family'],'difficulty':r['difficulty'],'brightness':r['brightness'],
                'ground_truth':r['boxes'],'predictions':[p]})
    return result

def save_checkpoint(path,head,optimizer,state,c,manifest_sha,sampler):
    tmp=path.with_suffix('.tmp')
    torch.save({'head':head.state_dict(),'optimizer':optimizer.state_dict(),'state':state,'config':c,
        'manifest_sha256':manifest_sha,'torch_rng':torch.get_rng_state(),
        'cuda_rng':torch.cuda.get_rng_state_all(),'numpy_rng':np.random.get_state(),
        'python_rng':random.getstate(),'sampler_rng':sampler.bit_generator.state},tmp)
    os.replace(tmp,path)

def gallery(run,out,preds,threshold):
    positives=[p for p in preds if p['ground_truth']]
    negatives=[p for p in preds if not p['ground_truth']]
    chosen=positives[:6]+negatives[:3]
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',15)
    page=Image.new('RGB',(900,70+math.ceil(len(chosen)/3)*330),(20,24,30))
    d=ImageDraw.Draw(page)
    d.text((12,12),'合成留出集：绿色真框 / 橙色预测；空预测同样保留',font=font,fill='white')
    for i,r in enumerate(chosen):
        im=Image.open(run/'dataset'/r['image']).convert('RGB')
        draw=ImageDraw.Draw(im)
        for box in r['ground_truth']: draw.rectangle(tuple(box),outline=(70,255,130),width=3)
        shown=0
        for p in r['predictions']:
            if p['score']>=threshold:
                draw.rectangle(tuple(p['xyxy']),outline=(255,170,50),width=3)
                shown+=1
        x=(i%3)*300; y=70+(i//3)*330
        page.paste(im.resize((300,300)),(x,y))
        d.text((x+6,y+304),f"{r['id']} 预测{shown}",font=font,fill='white')
    page.save(out/'test_gallery.png')

def train_arm(run,arm,c,rows,channels):
    out=run/arm
    device=get_device()
    seed_all(c['seed'])
    head=LocalizationHead(channels,c['head_initialization_seed']).to(device)
    optimizer=torch.optim.AdamW(head.parameters(),lr=c['learning_rate'],weight_decay=c['weight_decay'])
    initial_shared=hashlib.sha256()
    for key,tensor in head.state_dict().items():
        if not key.startswith('adapter.'):
            initial_shared.update(key.encode());initial_shared.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    write(out/'head_initialization_receipt.json',{'shared_head_sha256':initial_shared.hexdigest(),
        'initialization_seed':c['head_initialization_seed'],'encoder_frozen':True,'adapter_input_channels':channels})
    sampling_digest=hashlib.sha256()
    budget=Budget(run,c)
    manifest_sha=sha(run/'dataset/manifest.json')
    validation=[r for r in rows if r['split']=='validation']
    test=[r for r in rows if r['split']=='test']
    train=[r for r in rows if r['split']=='train']
    groups=sorted({r['group_id'] for r in train})
    sampler=np.random.default_rng(c['seed']+100)
    history=[]
    state={'updates':0,'stage':0,'stage_step':0,'best_validation_f1':-1.,'threshold':.5,
        'reached_group_limit':0,'stopped_on_gate':False}
    best_metric=None
    torch.cuda.reset_peak_memory_stats()
    try:
        for stage,limit in enumerate(c['curriculum_group_limits']):
            allowed=set(groups[:limit])
            pool=[r for r in train if r['group_id'] in allowed and r['difficulty']<=stage]
            state.update(stage=stage,stage_step=0,reached_group_limit=limit)
            stage_best=-1.
            for local_step in range(c['steps_per_stage']):
                budget.check()
                indices=sampler.integers(0,len(pool),size=c['batch_size'])
                batch=[pool[int(i)] for i in indices]
                ids=[r['id'] for r in batch]
                sampling_digest.update(json.dumps(ids,separators=(',',':')).encode())
                append(out/'sampling_schedule.jsonl',{'update':state['updates']+1,'stage':stage,'row_ids':ids})
                head.train()
                optimizer.zero_grad(set_to_none=True)
                obj,raw=head(batch_features(out,batch,device))
                loss,parts=loss_function(obj,raw,batch)
                if not torch.isfinite(loss): raise RuntimeError('nonfinite loss; no optimizer replay')
                loss.backward()
                grad=torch.nn.utils.clip_grad_norm_(head.parameters(),5,error_if_nonfinite=True)
                optimizer.step()
                state['updates']+=1
                state['stage_step']=local_step+1
                record={'update':state['updates'],'stage':stage,'groups':limit,'loss':float(loss.detach()),**parts}
                history.append(record)
                if state['updates']%10==0:
                    append(run/'journal.jsonl',{'event':'head_update','arm':arm,**record})
                if (local_step+1)%c['validation_interval']==0 or local_step+1==c['steps_per_stage']:
                    predictions=predict(head,out,validation,c,device)
                    selected=select_threshold(predictions,c['score_threshold_candidates'],c['localization_iou'])
                    stage_best=max(stage_best,selected['f1'])
                    record['validation_f1']=selected['f1']
                    record['selected_score_threshold']=selected['score_threshold']
                    if selected['f1']>state['best_validation_f1']:
                        state['best_validation_f1']=selected['f1']
                        state['threshold']=selected['score_threshold']
                        best_metric=selected
                        save_checkpoint(out/'best.pt',head,optimizer,state.copy(),c,manifest_sha,sampler)
                        write(out/'validation_at_best.json',predictions)
                    save_checkpoint(out/'latest.pt',head,optimizer,state.copy(),c,manifest_sha,sampler)
                    append(run/'journal.jsonl',{'event':'validation','arm':arm,'update':state['updates'],
                        'stage':stage,'localization_f1':selected['f1'],'score_threshold':selected['score_threshold']})
                    print(f"{arm}: stage {stage+1}, step {local_step+1}/{c['steps_per_stage']}, validation localization F1={selected['f1']:.4f}",flush=True)
            if stage_best<c['stage_validation_f1_gate'] and stage<len(c['curriculum_group_limits'])-1:
                state['stopped_on_gate']=True
                append(run/'journal.jsonl',{'event':'curriculum_gate_stop','arm':arm,'stage':stage,
                    'best_stage_validation_f1':stage_best,'required':c['stage_validation_f1_gate']})
                if not c['advance_when_budget_exhausted']: break
        # Only now access test predictions; test is never used for thresholds or model selection.
        checkpoint=torch.load(out/'best.pt',map_location=device,weights_only=False)
        assert checkpoint['manifest_sha256']==manifest_sha
        head.load_state_dict(checkpoint['head'],strict=True)
        threshold=checkpoint['state']['threshold']
        test_predictions=predict(head,out,test,c,device)
        test_metrics=evaluate(test_predictions,threshold,c['localization_iou'])
        write(out/'test_predictions.json',test_predictions)
        write(out/'test_metrics.json',test_metrics)
        gallery(run,out,test_predictions,threshold)
        summary={'arm':arm,'status':'completed_bounded_trial','updates':state['updates'],
            'sample_order_sha256':sampling_digest.hexdigest(),'shared_initial_head_sha256':initial_shared.hexdigest(),
            'curriculum_state':state,'best_validation':best_metric,'test':test_metrics,
            'trainable_parameters':sum(p.numel() for p in head.parameters()),
            'peak_head_training_cuda_bytes':torch.cuda.max_memory_allocated(),
            'scope':'synthetic single-instance localization, no real aurora F1 claim',
            'checkpoint_sha256':sha(out/'best.pt'),'threshold_source':'validation only',
            'pretrained_encoder_frozen':True,'common_head_same_architecture':True,
            'input_projection_channels_differ':True,'synthetic_source_sha256':manifest_sha}
        write(out/'summary.json',summary)
        with (out/'training_history.csv').open('w',encoding='utf-8',newline='') as f:
            fields=['update','stage','groups','loss','objectness','box','validation_f1','selected_score_threshold']
            writer=csv.DictWriter(f,fieldnames=fields)
            writer.writeheader(); writer.writerows(history)
        append(run/'journal.jsonl',{'event':'arm_complete','arm':arm,'updates':state['updates'],'test_f1':test_metrics['f1']})
    except BaseException as exc:
        save_checkpoint(out/'interrupted.pt',head,optimizer,state.copy(),c,manifest_sha,sampler)
        write(out/'failure.json',{'utc':utc(),'exception_type':type(exc).__name__,'message':str(exc),
            'completed_updates':state['updates'],'automatic_resume':False})
        raise

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',required=True)
    parser.add_argument('--arm',choices=['mobilenet','qwen'],required=True)
    args=parser.parse_args()
    run=Path(args.run)
    c=read(run/'resolved_config.json')
    rows=read(run/'dataset/manifest.json')['rows']
    channels=cache_features(run,args.arm,c,rows)
    train_arm(run,args.arm,c,rows,channels)

if __name__=='__main__':
    main()
