import copy, csv, gc, json, math, os, pathlib, random, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from common import *

AMP_SKIPS=0

def targets(rec,device=DEVICE):
    b=torch.tensor(rec['boxes'],dtype=torch.float32,device=device).reshape(-1,4)
    return dict(boxes=b,labels=torch.ones(len(b),dtype=torch.int64,device=device))

@torch.no_grad()
def eval_detector(model,rows,loss=False):
    records=[];losses=[]
    model.eval()
    for rec in rows:
        x=tensor_image(source_image(rec)).to(DEVICE)
        out=model([x])[0]
        boxes,scores=filter_boxes(out['boxes'].cpu(),out['scores'].cpu())
        records.append(dict(id=rec['id'],filename=rec['filename'],group_id=rec['group_id'],boxes=boxes,scores=scores,**score_image(rec['boxes'],boxes)))
    if loss:
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(199);torch.cuda.manual_seed_all(199);model.train()
            for rec in rows:
                x=tensor_image(source_image(rec)).to(DEVICE)
                v=model([x],[targets(rec)])
                losses.append(float(sum(v.values()).detach().cpu()))
        model.eval()
    return records,aggregate(records),float(np.mean(losses)) if losses else None

def train_detector(regime):
    global AMP_SKIPS
    cfg=read('protocol.json')['detector'];rows=read(f'data/train_{regime}.json')['records'];dev=read('data/development_labels.json')['records']
    seed(26);model=load_detector().to(DEVICE);model.train()
    backbone=[p for n,p in model.named_parameters() if p.requires_grad and n.startswith('backbone')]
    head=[p for n,p in model.named_parameters() if p.requires_grad and not n.startswith('backbone')]
    opt=torch.optim.AdamW([dict(params=backbone,lr=cfg['lr_backbone']),dict(params=head,lr=cfg['lr_head'])],weight_decay=cfg['weight_decay'])
    steps_epoch=math.ceil(len(rows)/cfg['batch']);maxsteps=steps_epoch*cfg['epochs']
    scheduler=torch.optim.lr_scheduler.LambdaLR(opt,lambda n:.05+.95*.5*(1+math.cos(math.pi*min(n,maxsteps)/maxsteps)))
    scaler=torch.amp.GradScaler('cuda')
    selected=None;best=-1;step=0
    rng=random.Random(26);aug=random.Random(2601)
    event('detector_start',regime=regime,images=len(rows),unique_updates_budget=maxsteps)
    for epoch in range(1,cfg['epochs']+1):
        order=list(range(len(rows)));rng.shuffle(order);epoch_losses=[]
        for i in range(0,len(order),cfg['batch']):
            budget();batch=order[i:i+cfg['batch']]
            event('update_start',component='detector',regime=regime,step=step+1,ids=[rows[j]['id'] for j in batch])
            before_cpu=torch.get_rng_state();before_cuda=torch.cuda.get_rng_state_all();before_aug=aug.getstate()
            for trial in range(25):
                budget();opt.zero_grad(set_to_none=True);tot=0
                if trial:
                    torch.set_rng_state(before_cpu);torch.cuda.set_rng_state_all(before_cuda);aug.setstate(before_aug)
                event('amp_attempt_start',regime=regime,step=step+1,trial=trial+1,scale=float(scaler.get_scale()),ids=[rows[j]['id'] for j in batch])
                for j in batch:
                    rec=rows[j];im=source_image(rec);t=targets(rec)
                    if aug.random()<.5:
                        im=im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                        if len(t['boxes']):
                            b=t['boxes'].clone();t['boxes'][:,0]=im.width-b[:,2];t['boxes'][:,2]=im.width-b[:,0]
                    x=tensor_image(im).to(DEVICE)
                    with torch.autocast('cuda',dtype=torch.float16):lossdict=model([x],[t]);value=sum(lossdict.values())/len(batch)
                    if not torch.isfinite(value):raise RuntimeError('Nonfinite detector training loss')
                    scaler.scale(value).backward();tot+=float(value.detach())
                scaler.unscale_(opt);grad=float(torch.nn.utils.clip_grad_norm_(model.parameters(),5.0));oldscale=float(scaler.get_scale())
                scaler.step(opt);scaler.update()
                if scaler.get_scale()<oldscale:
                    AMP_SKIPS+=1
                    event('amp_skipped_update',regime=regime,step=step+1,trial=trial+1,old_scale=oldscale,new_scale=float(scaler.get_scale()),loss=tot,completed_optimizer_update=False)
                    if AMP_SKIPS>24:
                        save_checkpoint(f'results/checkpoints/{regime}_amp_budget_exhausted_after{step}.pt',dict(model={k:v.detach().cpu() for k,v in model.state_dict().items()},optimizer=opt.state_dict(),scaler=scaler.state_dict(),scheduler=scheduler.state_dict(),step=step,epoch=epoch,batch_cursor=i,rng_torch=before_cpu,rng_cuda=before_cuda,rng_augment=before_aug,unfinished_batch_ids=[rows[j]['id'] for j in batch]))
                        raise RuntimeError('AMP retry budget exhausted; complete state preserved')
                    continue
                break
            else:raise RuntimeError('No optimizer completion within AMP attempt limit')
            scheduler.step();step+=1;epoch_losses.append(tot)
            event('update_complete',component='detector',regime=regime,step=step,loss=tot,grad_norm=grad,amp_scale=float(scaler.get_scale()))
        event('detector_epoch',regime=regime,epoch=epoch,step=step,loss=float(np.mean(epoch_losses)))
        if epoch%cfg['eval_every_epochs']==0:
            model.eval();pred,metrics,dl=eval_detector(model,dev,loss=True)
            cpu={k:v.detach().cpu() for k,v in model.state_dict().items()};rel=f'results/checkpoints/{regime}_detector_epoch{epoch:02d}.pt'
            save_checkpoint(rel,dict(model=cpu,epoch=epoch,step=step,metrics=metrics,development_loss=dl,regime=regime))
            dump(f'results/detector_predictions/{regime}_epoch{epoch:02d}.json',dict(records=pred,metrics=metrics,development_loss=dl))
            if metrics['all']['f1']>best:
                best=metrics['all']['f1'];selected=dict(path=rel,sha256=sha(ROOT/rel),epoch=epoch,metrics=metrics,development_loss=dl)
            event('detector_development',regime=regime,epoch=epoch,all_F1=metrics['all']['f1'],development_loss=dl,selected_epoch=selected['epoch'])
            model.train()
    save_checkpoint(f'results/checkpoints/{regime}_detector_final_full.pt',dict(model={k:v.detach().cpu() for k,v in model.state_dict().items()},optimizer=opt.state_dict(),scaler=scaler.state_dict(),scheduler=scheduler.state_dict(),step=step,rng_torch=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state_all(),rng_python=random.getstate(),regime=regime))
    dump(f'results/{regime}_detector_selection.json',selected,exclusive=True)
    event('detector_complete',regime=regime,steps=step,selected=selected['path'],all_F1=best)
    del model,opt,scaler;gc.collect();torch.cuda.empty_cache()
    return selected

@torch.no_grad()
def cache_features(regime,encoder):
    selected=read(f'results/{regime}_detector_selection.json')
    if sha(ROOT/selected['path'])!=selected['sha256']:raise RuntimeError('Selected detector SHA changed')
    obj=torch.load(ROOT/selected['path'],map_location='cpu',weights_only=False)
    model=load_detector(obj['model']).to(DEVICE).eval()
    datasets=[('train',read(f'data/train_{regime}.json')['records']),('development',read('data/development_labels.json')['records'])]
    cache={};recalls=[]
    for split,rows in datasets:
        for index,rec in enumerate(rows):
            budget();im=source_image(rec);x=tensor_image(im).to(DEVICE)
            out=model([x])[0];order=torch.argsort(out['scores'],descending=True)[:40]
            boxes=out['boxes'][order].detach().cpu();scores=out['scores'][order].detach().cpu()
            real_proposals=boxes.tolist()
            if split=='train' and rec['boxes']:
                # Ground truth is used only to create supervised TRAINING RoIs.
                b=torch.tensor(rec['boxes'],dtype=torch.float32)
                gen=torch.Generator().manual_seed(int(rec['sha256'][:8],16))
                size=(b[:,2:]-b[:,:2]);jitter=(torch.rand(b.shape,generator=gen)-.5)*.20*torch.cat([size,size],1)
                j=b+jitter;j[:,[0,2]].clamp_(0,im.width);j[:,[1,3]].clamp_(0,im.height)
                boxes=torch.cat([boxes,b,j]);scores=torch.cat([scores,torch.full((len(b)*2,),.5)])
            image_list,_=model.transform([x],None)
            backbone=model.backbone(image_list.tensors)
            if torch.is_tensor(backbone):backbone={'0':backbone}
            scaled=boxes.to(DEVICE)*torch.tensor([image_list.image_sizes[0][1]/im.width,image_list.image_sizes[0][0]/im.height]*2,device=DEVICE)
            pooled=model.roi_heads.box_roi_pool(backbone,[scaled],image_list.image_sizes)
            roi=model.roi_heads.box_head(pooled).cpu()
            patches=[]
            for b in boxes.tolist():
                xx1,yy1,xx2,yy2=b;pad=.1*max(xx2-xx1,yy2-yy1)
                patches.append(im.crop((max(0,xx1-pad),max(0,yy1-pad),min(im.width,xx2+pad),min(im.height,yy2+pad))))
            local=encoder.images(patches);global_feat=encoder.images([im])[0]
            geometry=boxes/torch.tensor([im.width,im.height,im.width,im.height]);wh=geometry[:,2:]-geometry[:,:2]
            geometry=torch.cat([geometry,wh,(wh[:,0]*wh[:,1])[:,None],(wh[:,0]/wh[:,1].clamp_min(1e-6))[:,None]],1)
            logits=torch.logit(scores.clamp(.001,.999))[:,None]
            feat=torch.cat([roi,local,global_feat.expand(len(boxes),-1),geometry,logits],1).float()
            if not torch.isfinite(feat).all():raise RuntimeError('Nonfinite features')
            gt=rec['boxes'];overlap=ious(boxes.tolist(),gt)
            maxima=overlap.max(1) if len(gt) and len(boxes) else np.zeros(len(boxes))
            labels=torch.tensor(maxima>=.5,dtype=torch.float32);valid=torch.tensor((maxima>=.5)|(maxima<.3))
            if split=='development':
                o=ious(real_proposals,gt);hit=(o.max(0)>.5).tolist() if len(real_proposals) and len(gt) else [False]*len(gt)
                recalls.extend(hit)
            cache[rec['id']]=dict(id=rec['id'],split=split,features=feat,boxes=boxes,scores=scores,labels=labels,valid=valid,ground_truth_training_candidates_added=(split=='train'),original_proposals=len(real_proposals),gt_count=len(gt))
            event('features_cached',regime=regime,split=split,id=rec['id'],index=index+1,images=len(rows),proposals=len(boxes))
    path=ROOT/f'results/{regime}_features.pt';torch.save(cache,path)
    recall=sum(recalls)/len(recalls) if recalls else 0
    receipt=dict(regime=regime,records=len(cache),path=str(path.relative_to(ROOT)),sha256=sha(path),development_targets=len(recalls),development_proposal_hits=sum(recalls),development_proposal_recall=recall,minimum_recall=.75,knowledge_stage_allowed=recall>=.75,selected_detector=selected)
    dump(f'results/{regime}_feature_receipt.json',receipt,exclusive=True)
    event('feature_cache_complete',**receipt)
    del model,obj;gc.collect();torch.cuda.empty_cache()
    return receipt

class Head(nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind
        self.visual=nn.Sequential(nn.LayerNorm(2056),nn.Linear(2056,128),nn.GELU(),nn.Linear(128,1))
        self.vision_projection=nn.Sequential(nn.LayerNorm(2056),nn.Linear(2056,128),nn.GELU())
        self.text_projection=nn.Sequential(nn.Linear(512,128),nn.GELU())
        self.fusion=nn.Sequential(nn.Linear(384,128),nn.GELU(),nn.Linear(128,1))
        self.gate=nn.Sequential(nn.Linear(384,64),nn.GELU(),nn.Linear(64,1))
    def forward(self,x,text):
        # x includes frozen image/RoI/geometry features and the detector logit.
        v=x[:,:-1];base=x[:,-1]+self.visual(v).squeeze(-1)
        none=(text.abs().sum(-1)==0)
        image=self.vision_projection(v)[:,None,:].expand(-1,len(text),-1)
        t=self.text_projection(text)[None,:,:].expand(len(x),-1,-1)
        z=torch.cat([image,t,image*t],-1)
        delta=self.fusion(z).squeeze(-1);weight=torch.sigmoid(self.gate(z).squeeze(-1))
        if self.kind=='M0_visual':delta=delta*0
        elif self.kind=='M2_selective':delta=delta*weight
        delta=delta*(~none).float()[None,:]
        return base[:,None]+delta,weight

def bce_by_image(logits,cache):
    ys=cache['labels'].to(DEVICE);ok=cache['valid'].to(DEVICE)
    losses=F.binary_cross_entropy_with_logits(logits,ys[:,None].expand_as(logits),reduction='none')
    pieces=[]
    for cls in [0,1]:
        sel=ok&(ys==cls)
        if sel.any():pieces.append(losses[sel].mean(0))
    if not pieces:return logits.sum(0)*0
    return torch.stack(pieces).mean(0)

@torch.no_grad()
def eval_head(head,cache,texts,regime,kind):
    dev=read('data/development_labels.json')['records'];conditions=list(texts);t=torch.stack([texts[k] for k in conditions]).to(DEVICE)
    records={k:[] for k in conditions};head.eval()
    for rec in dev:
        item=cache[rec['id']];x=item['features'].to(DEVICE)
        logits,gates=head(x,t);scores=logits.sigmoid().cpu()
        for i,k in enumerate(conditions):
            boxes,ss=filter_boxes(item['boxes'],scores[:,i])
            records[k].append(dict(id=rec['id'],filename=rec['filename'],group_id=rec['group_id'],boxes=boxes,scores=ss,mean_gate=float(gates[:,i].mean().cpu()) if len(gates) else None,**score_image(rec['boxes'],boxes)))
    report=dict(regime=regime,method=kind,conditions={k:dict(metrics=aggregate(v),records=v) for k,v in records.items()})
    dump(f'results/head_predictions/{regime}_{kind}.json',report,exclusive=True)
    return report

def train_heads(regime,texts):
    cfg=read('protocol.json')['heads'];cache=torch.load(ROOT/f'results/{regime}_features.pt',map_location='cpu',weights_only=False)
    rows=read(f'data/train_{regime}.json')['records'];ids=[r['id'] for r in rows]
    trainconditions=cfg['conditions'];t=torch.stack([texts[k] for k in trainconditions]).to(DEVICE)
    outputs={}
    for kind in cfg['methods']:
        seed(26);head=Head(kind).to(DEVICE);head.train()
        opt=torch.optim.AdamW(head.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
        schedule=torch.optim.lr_scheduler.LambdaLR(opt,lambda n:.05+.95*.5*(1+math.cos(math.pi*min(n,cfg['updates'])/cfg['updates'])))
        order_rng=random.Random(26);order=[];cursor=0
        event('head_start',regime=regime,method=kind,updates=cfg['updates'],parameters=sum(p.numel() for p in head.parameters()))
        for step in range(1,cfg['updates']+1):
            budget()
            if cursor+cfg['batch_images']>len(order):order=ids.copy();order_rng.shuffle(order);cursor=0
            batch=order[cursor:cursor+cfg['batch_images']];cursor+=cfg['batch_images']
            event('update_start',component='head',regime=regime,method=kind,step=step,ids=batch,conditions=trainconditions)
            opt.zero_grad(set_to_none=True);total=0
            for id_ in batch:
                item=cache[id_];x=item['features'].to(DEVICE)
                scores,gates=head(x,t);ls=bce_by_image(scores,item);value=ls.mean()
                if kind=='M2_selective' and len(x):
                    cons=F.mse_loss(scores[:,[2,3]].sigmoid(),scores[:,[0]].sigmoid().detach().expand(-1,2))
                    gain=F.relu(ls[1]-ls[0].detach()+.02)*(ls[0].detach()>.1)
                    value=value+.5*cons+.25*gain
                value=value/len(batch)
                if not torch.isfinite(value):raise RuntimeError('Nonfinite head loss')
                value.backward();total+=float(value.detach())
            grad=float(torch.nn.utils.clip_grad_norm_(head.parameters(),5.0));opt.step();schedule.step()
            event('update_complete',component='head',regime=regime,method=kind,step=step,loss=total,grad_norm=grad)
        head.eval()
        for p in head.parameters():p.grad=None
        save_checkpoint(f'results/checkpoints/{regime}_{kind}_final400.pt',dict(model={k:v.detach().cpu() for k,v in head.state_dict().items()},optimizer=opt.state_dict(),step=cfg['updates'],regime=regime,method=kind))
        outputs[kind]=eval_head(head,cache,texts,regime,kind)
        event('head_complete',regime=regime,method=kind,related_F1=outputs[kind]['conditions']['related']['metrics']['all']['f1'])
        del head,opt;gc.collect();torch.cuda.empty_cache()
    return outputs

def decide(outputs):
    conditions={};eligible=[]
    for regime,methods in outputs.items():
        if not methods:conditions[regime]=dict(eligible=False,reason='Candidate recall below predeclared75percent');continue
        def m(kind,c,g='all'):return methods[kind]['conditions'][c]['metrics'][g]
        f0=m('M0_visual','related')['f1'];f1=m('M1_fusion','related')['f1'];f2=m('M2_selective','related')['f1']
        harm1=m('M1_fusion','none')['f1']-m('M1_fusion','wrong_brightness')['f1']
        harm2=m('M2_selective','none')['f1']-m('M2_selective','wrong_brightness')['f1']
        tests=dict(gain_vs_M0=f2-f0>=.03,gain_vs_M1=f2-f1>=.03,positive_knowledge_gain=f2>m('M2_selective','none')['f1'],baseline_harm_measurable=harm1>=.01,harm_halved=harm1>=.01 and harm2<=.5*harm1,
            negative_FP_no_increase=m('M2_selective','related','negative')['fp']<=min(m('M0_visual','related','negative')['fp'],m('M1_fusion','related','negative')['fp']),
            multi_TP_no_decrease=m('M2_selective','related','multi')['tp']>=max(m('M0_visual','related','multi')['tp'],m('M1_fusion','related','multi')['tp']))
        conditions[regime]=dict(eligible=all(tests.values()),tests=tests,M0=f0,M1=f1,M2=f2,M1_harm=harm1,M2_harm=harm2)
        if all(tests.values()):eligible.append(regime)
    result=dict(state='ENGINEERING_DECISION',time=now(),regimes=conditions,qualifying=eligible,next_action='Prepare bounded three-seed followup protocol; independent labels still required' if eligible else 'Stop automatic training; report results and bottleneck; no prompt/seed sweep',publication_conclusion=False)
    dump('results/engineering_decision.json',result,exclusive=True);return result

def main():
    binding=verify_binding();seed(26)
    if list((ROOT/'results').glob('*_detector_selection.json')):raise RuntimeError('Existing real result; automatic resume forbidden')
    event('pipeline_start',binding_sha256=binding)
    for regime in ['few','full']:train_detector(regime)
    event('all_detector_training_complete')
    enc=TextImageEncoder();texts,counts=enc.texts(read('data/text_conditions.json')['packs'])
    textpath=ROOT/'results/text_features.pt';torch.save(texts,textpath)
    dump('results/text_feature_receipt.json',dict(sha256=sha(textpath),tokens_by_clause=counts,truncation=False,updates=0,generations=0))
    receipts={regime:cache_features(regime,enc) for regime in ['few','full']}
    del enc;gc.collect();torch.cuda.empty_cache()
    outputs={regime:(train_heads(regime,texts) if receipts[regime]['knowledge_stage_allowed'] else {}) for regime in ['few','full']}
    result=decide(outputs)
    verify_binding()
    dump('results/computation_receipt.json',dict(state='COMPUTATION_COMPLETE_PENDING_AUDIT',time=now(),binding_sha256=binding,regimes=receipts,decision=result,real_generations=0,all_updates_journaled=True),exclusive=True)
    event('computation_complete',qualifying=result['qualifying'])

if __name__=='__main__':main()
