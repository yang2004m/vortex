"""Manual training entry. No network downloads, no modification of old projects."""
from __future__ import annotations
import argparse, contextlib, datetime, gc, hashlib, html, json, math, os
from pathlib import Path
import random, signal, sys, time, traceback, uuid
import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
STOP = False

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))

def digest(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

def write(p, value):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, p)

def log(run, stage, **fields):
    record = dict(time=datetime.datetime.now().astimezone().isoformat(), stage=stage, **fields)
    if run:
        with (Path(run)/'journal.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+'\n'); f.flush(); os.fsync(f.fileno())
        write(Path(run)/'live.json', record)
    print('['+record['time'][11:19]+'] '+stage+' | '+' | '.join(f'{k}={v}' for k,v in fields.items()), flush=True)

def load_config(path):
    c = read(path)
    for k in ('existing_project','dataset','real_collection'):
        c[k] = str((ROOT/c[k]).resolve())
    if c.get('model_dir'):
        c['model_dir'] = str((ROOT/c['model_dir']).resolve())
    else:
        c['model_dir'] = str(Path(c['existing_project'])/'_models/Qwen3-VL-Embedding-2B')
    for key in ('epochs','batch_size','encode_batch_size','rank'):
        if type(c[key]) is not int or c[key]<1:
            raise ValueError('Invalid '+key)
    if c['learning_rate']<=0 or not 0<c['residual_scale']<=0.5:
        raise ValueError('Invalid learning rate or residual scale')
    return c

def setup(c):
    sys.path.insert(0, c['existing_project'])
    sys.path.insert(0, str(Path(c['existing_project'])/'_pylibs'))
    os.environ['HF_HUB_OFFLINE']='1'; os.environ['TRANSFORMERS_OFFLINE']='1'

def manifest(c, bank):
    lookup = {cat:i for i,g in enumerate(bank['groups']) for cat in g['source_categories']}
    rows=[]; group_splits={}
    source=Path(c['dataset'])/'regions.jsonl'
    for line in source.read_text(encoding='utf-8').splitlines():
        r=json.loads(line)
        if r['category_id'] not in lookup:
            continue
        split=r['split']; parent=r.get('geometry_parent_id',r['group_id'])
        if parent in group_splits and group_splits[parent]!=split:
            raise ValueError('Sibling leakage: '+parent)
        group_splits[parent]=split
        image=Path(c['dataset'])/r['image']; sha=r['image_sha256']
        if not image.is_file() or digest(image)!=sha:
            raise ValueError('Image SHA mismatch: '+str(image))
        for j, region in enumerate(r['regions']):
            rows.append(dict(id=r['id']+f'_r{j}', image=str(image), image_sha256=sha,
                group=parent, split=split, label=lookup[r['category_id']],
                box=region['bbox_xyxy_original'], category=r['category_id'], size=r['size']))
    for split in ('train','validation','test'):
        if {r['label'] for r in rows if r['split']==split}!=set(range(len(bank['groups']))):
            raise ValueError('Missing classes in '+split)
    return rows

def crop_box(box, size, factor):
    w,h=size; x1,y1,x2,y2=map(float,box)
    if not (0<=x1<x2<=w and 0<=y1<y2<=h):
        raise ValueError('Invalid original-image xyxy')
    cx,cy=(x1+x2)/2,(y1+y2)/2; bw,bh=(x2-x1)*factor,(y2-y1)*factor
    return (max(0,math.floor(cx-bw/2)),max(0,math.floor(cy-bh/2)),
            min(w,math.ceil(cx+bw/2)),min(h,math.ceil(cy+bh/2)))

def load_crop(row, factor):
    with Image.open(row['image']) as source:
        if source.getexif().get(274,1)!=1:
            raise ValueError('EXIF orientation requires explicit annotation mapping')
        image=source.convert('RGB')
        if list(image.size)!=list(row['size']):
            raise ValueError('Dimension mismatch')
        return image.crop(crop_box(row['box'],image.size,factor))

def cache_context(c):
    model=Path(c['model_dir']); wrapper=model/'scripts/qwen3_vl_embedding.py'
    stamp=read(Path(c['existing_project'])/'_models/model_stamp.json')
    weights=model/'model.safetensors'
    if not wrapper.is_file() or not weights.is_file():
        raise FileNotFoundError('Local model or official wrapper missing: '+str(model))
    actual=digest(weights)
    if actual!=stamp['weights_sha256']:
        raise ValueError('Model SHA differs from verified downloaded checkpoint')
    model_config=read(model/'config.json')
    if model_config['text_config']['hidden_size']!=2048:
        raise ValueError('Expected Embedding-2B 2048-dimensional output')
    processor_files={str(p.relative_to(model)):digest(p) for p in model.iterdir()
                     if p.is_file() and p.suffix in ('.json','.jinja','.txt')}
    return dict(weights_sha256=actual,wrapper_sha256=digest(wrapper),processor_files=processor_files,
        adapter_code_sha=digest(Path(c['existing_project'])/'src/qwen_adapter.py'),
        dtype=c['dtype'],instruction=c['instruction'],min_pixels=c['min_pixels'],max_pixels=c['max_pixels'],dim=2048)

class CachedEncoder:
    def __init__(self,c,run,context):
        self.c,self.run,self.context=c,Path(run),context
        self.cache=ROOT/'cache'; self.cache.mkdir(exist_ok=True)
        self.encoder=None; self.started=0; self.completed=0; self.hits=0

    def ensure(self):
        if self.encoder is None:
            from src.qwen_adapter import QwenEmbeddingAdapter
            log(self.run,'MODEL_LOAD',dtype=self.c['dtype'])
            self.encoder=QwenEmbeddingAdapter(model_dir=self.c['model_dir'],
                wrapper_path=str(Path(self.c['model_dir'])/'scripts/qwen3_vl_embedding.py'),
                instruction=self.c['instruction'],max_pixels=self.c['max_pixels'],
                min_pixels=self.c['min_pixels'],dtype=self.c['dtype']).load()
            for p in self.encoder._embedder.model.parameters():p.requires_grad_(False)

    def encode(self, entries, kind, tag):
        out=[]; t=time.monotonic(); batch=self.c['encode_batch_size']
        for start in range(0,len(entries),batch):
            if STOP:raise KeyboardInterrupt()
            part=entries[start:start+batch]; vectors={}; missing=[]
            for index,entry in enumerate(part):
                key=fingerprint(dict(context=self.context,kind=kind,payload=entry['key']))
                path=self.cache/(key+'.npy')
                if path.exists():
                    v=np.load(path,allow_pickle=False)
                    if v.shape!=(2048,) or not np.isfinite(v).all() or abs(np.linalg.norm(v)-1)>1e-3:
                        raise ValueError('Corrupt cache '+str(path))
                    vectors[index]=v; self.hits+=1
                else:missing.append((index,entry,path))
            if missing:
                self.ensure()
                values=[x[1]['load']() for x in missing]
                self.started+=len(values)
                log(self.run,'ENCODE_BEGIN',kind=kind,tag=tag,batch_items=len(values),started=self.started,completed=self.completed)
                emb=self.encoder.embed_images(values) if kind=='image' else self.encoder.embed_texts(values)
                if emb.shape!=(len(values),2048) or not np.isfinite(emb).all():
                    raise ValueError('Invalid embedding matrix')
                if not np.allclose(np.linalg.norm(emb,axis=1),1,atol=1e-3):
                    raise ValueError('Encoder outputs are not unit vectors')
                self.completed+=len(values)
                for (index,entry,path),v in zip(missing,emb):
                    tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
                    with tmp.open('wb') as f:np.save(f,v.astype(np.float32)); f.flush(); os.fsync(f.fileno())
                    os.replace(tmp,path); vectors[index]=v
                log(self.run,'ENCODE_END',kind=kind,tag=tag,batch_items=len(values),started=self.started,completed=self.completed)
            out.extend(vectors[i] for i in range(len(part)))
            done=start+len(part); elapsed=time.monotonic()-t
            log(self.run,'ENCODE',tag=tag,done=done,total=len(entries),cache_hits=self.hits,
                new_started=self.started,new_completed=self.completed,eta_seconds=round(elapsed/max(done,1)*(len(entries)-done),1))
        return np.stack(out)

    def release(self):
        self.encoder=None; gc.collect()
        import torch
        if torch.cuda.is_available():torch.cuda.empty_cache()

def region_entries(rows,c):
    return [dict(key=dict(sha=r['image_sha256'],crop=crop_box(r['box'],r['size'],c['context_factor'])),
                 load=lambda r=r:load_crop(r,c['context_factor'])) for r in rows]

def text_entries(bank,field):
    return [dict(key=text,load=lambda text=text:text) for g in bank['groups'] for text in g[field]]

def make_adapter(c,dim=2048):
    import torch
    from torch import nn
    from torch.nn import functional as F
    class Residual(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm=nn.LayerNorm(dim)
            self.down=nn.Linear(dim,c['rank'],bias=False)
            self.up=nn.Linear(c['rank'],dim,bias=False)
            nn.init.zeros_(self.up.weight)
        def forward(self,x):
            return F.normalize(x+c['residual_scale']*self.up(F.gelu(self.down(self.norm(x)))),dim=-1)
    class Pair(nn.Module):
        def __init__(self):
            super().__init__();self.image=Residual();self.text=Residual()
        def forward(self,x,t,n):
            v,u=self.image(x),self.text(t)
            logits=(v@u.T).reshape(len(v),-1,n).mean(-1)/c['temperature']
            anchor=(1-(v*x).sum(-1)).mean()+(1-(u*t).sum(-1)).mean()
            return logits,anchor
    return Pair()

def metrics(logits,labels,classes):
    pred=np.asarray(logits).argmax(1); labels=np.asarray(labels); cm=np.zeros((classes,classes),dtype=int)
    for a,b in zip(labels,pred):cm[a,b]+=1
    f=[]
    for j in range(classes):
        tp=int(cm[j,j]); denom=int(cm[j].sum()+cm[:,j].sum());f.append(2*tp/denom if denom else 0.)
    return dict(accuracy=float((pred==labels).mean()),macro_f1=float(np.mean(f)),per_class_f1=f,confusion=cm.tolist())

def evaluate(model,x,y,t,n,c,device):
    import torch
    from torch.nn import functional as F
    model.eval();all_logits=[];total=0.
    with torch.inference_mode():
        for start in range(0,len(x),c['batch_size']):
            xx=x[start:start+c['batch_size']].to(device); yy=y[start:start+len(xx)].to(device)
            logits,_=model(xx,t,n);total+=float(F.cross_entropy(logits,yy,reduction='sum'))
            all_logits.append(logits.cpu().numpy())
    result=metrics(np.concatenate(all_logits),y.numpy(),len(t)//n); result['loss']=total/len(x)
    return result

def save_checkpoint(path,payload):
    import torch
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('wb') as f:torch.save(payload,f);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)

def acquire(run):
    path=ROOT/'active.lock'
    try:fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL)
    except FileExistsError:raise RuntimeError('active.lock exists; verify the old process exited before clearing it. No duplicate launch.')
    with os.fdopen(fd,'w') as f:json.dump(dict(pid=os.getpid(),run=str(run)),f)
    return path

def training(c,bank,rows,run,enc,resume=False):
    import torch
    from torch.nn import functional as F
    random.seed(c['seed']);np.random.seed(c['seed']);torch.manual_seed(c['seed'])
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    selected=[r for r in rows if r['split'] in ('train','validation')]
    emb=enc.encode(region_entries(selected,c),'image','ROI_TRAIN_VALIDATION')
    txt=enc.encode(text_entries(bank,'main'),'text','MAIN_TEXT')
    held=enc.encode(text_entries(bank,'heldout'),'text','HELDOUT_VALIDATION_ONLY')
    enc.release();device='cuda' if torch.cuda.is_available() else 'cpu'
    train_idx=[i for i,r in enumerate(selected) if r['split']=='train'];val_idx=[i for i,r in enumerate(selected) if r['split']=='validation']
    x=torch.tensor(emb[train_idx]);vx=torch.tensor(emb[val_idx]);labels=[r['label'] for r in selected]
    y=torch.tensor([labels[i] for i in train_idx]);vy=torch.tensor([labels[i] for i in val_idx])
    t=torch.tensor(txt,device=device);ht=torch.tensor(held,device=device)
    class_counts=torch.bincount(y,minlength=len(bank['groups'])).float().to(device)
    class_weights=len(y)/(len(bank['groups'])*class_counts)
    n=len(bank['groups'][0]['main']);hn=len(bank['groups'][0]['heldout'])
    model=make_adapter(c).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=c['learning_rate'],weight_decay=c['weight_decay'])
    batches=math.ceil(len(x)/c['batch_size']);total_steps=c['epochs']*batches
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=total_steps)
    step=0;epoch=0;cursor=0;best=float('inf');history=[]
    if resume:
        state=torch.load(run/'last.pt',map_location='cpu',weights_only=False)
        if state['config']!=c:raise ValueError('Resume configuration mismatch')
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler'])
        for value in optimizer.state.values():
            for key,v in value.items():
                if torch.is_tensor(v):value[key]=v.to(device)
        step,epoch,cursor,best,history=state['step'],state['epoch'],state['cursor'],state['best'],state['history']
        torch.set_rng_state(state['torch_rng']);random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng'])
        if device=='cuda' and state['cuda_rng'] is not None:torch.cuda.set_rng_state_all(state['cuda_rng'])
    else:
        baseline=evaluate(model,vx,vy,t,n,c,device)
        write(run/'baseline_validation.json',baseline)
        log(run,'BASELINE',**baseline)
    def checkpoint():
        return dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
            config=c,bank=bank,epoch=epoch,cursor=cursor,step=step,best=best,history=history,
            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if device=='cuda' else None,
            python_rng=random.getstate(),numpy_rng=np.random.get_state())
    started=time.monotonic();first_step=step
    for current in range(epoch,c['epochs']):
        epoch=current
        order=np.random.default_rng(c['seed']+current).permutation(len(x))
        model.train()
        for b in range(cursor,batches):
            if STOP:
                cursor=b;save_checkpoint(run/'last.pt',checkpoint());log(run,'PAUSED',epoch=epoch+1,next_batch=b+1,updates=step)
                return False
            ids=order[b*c['batch_size']:(b+1)*c['batch_size']]
            xx=x[ids].to(device);yy=y[ids].to(device)
            optimizer.zero_grad(set_to_none=True);logits,anchor=model(xx,t,n)
            ce=F.cross_entropy(logits,yy,weight=class_weights);loss=ce+c['anchor_weight']*anchor
            if not torch.isfinite(loss):raise ValueError('Non-finite adapter loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);optimizer.step();scheduler.step()
            step+=1;cursor=b+1
            elapsed=time.monotonic()-started
            log(run,'TRAIN',epoch=f'{epoch+1}/{c["epochs"]}',batch=f'{b+1}/{batches}',
                loss=round(float(loss),6),class_ce=round(float(ce),6),anchor=round(float(anchor),6),
                lr=round(optimizer.param_groups[0]['lr'],9),updates=f'{step}/{total_steps}',
                eta_seconds=round(elapsed/max(1,step-first_step)*(total_steps-step),1))
        valid=evaluate(model,vx,vy,t,n,c,device);paraphrase=evaluate(model,vx,vy,ht,hn,c,device)
        history.append(dict(epoch=epoch+1,updates=step,validation=valid,heldout_text=paraphrase))
        improved=valid['loss']<best
        if improved:best=valid['loss']
        epoch=current+1;cursor=0
        if improved:save_checkpoint(run/'best.pt',checkpoint())
        save_checkpoint(run/'last.pt',checkpoint());write(run/'history.json',history)
        log(run,'VALIDATION',epoch=epoch,loss=round(valid['loss'],6),macro_f1=round(valid['macro_f1'],4),
            heldout_f1=round(paraphrase['macro_f1'],4),best=improved)
    save_checkpoint(run/'final.pt',checkpoint())
    model.load_state_dict(torch.load(run/'best.pt',map_location=device,weights_only=False)['model'])
    write(run/'best_validation.json',evaluate(model,vx,vy,t,n,c,device))
    write(run/'best_heldout_validation.json',evaluate(model,vx,vy,ht,hn,c,device))
    render_history(run,history)
    events=[json.loads(line) for line in (run/'journal.jsonl').read_text(encoding='utf-8').splitlines()]
    cumulative_started=sum(e['batch_items'] for e in events if e['stage']=='ENCODE_BEGIN')
    cumulative_completed=sum(e['batch_items'] for e in events if e['stage']=='ENCODE_END')
    write(run/'completion_receipt.json',dict(status='PASS' if cumulative_started==cumulative_completed else 'COMPLETE_WITH_PRIOR_ENCODING_FAILURE',adapter_updates=step,planned_updates=total_steps,
        encoder_optimizer_updates=0,encoder_new_started=enc.started,encoder_new_completed=enc.completed,
        cumulative_encoder_started=cumulative_started,cumulative_encoder_completed=cumulative_completed,
        encoder_cache_hits=enc.hits,test_used=False,training_domain='synthetic_boxes',
        classes=[g['id'] for g in bank['groups']],best_sha256=digest(run/'best.pt'),final_sha256=digest(run/'final.pt')))
    log(run,'COMPLETE',adapter_updates=step,encoder_updates=0,report=str(run/'training_report.html'))
    return True

def render_history(run,history):
    rows=''.join(f'<tr><td>{r["epoch"]}</td><td>{r["validation"]["loss"]:.5f}</td><td>{r["validation"]["macro_f1"]:.4f}</td><td>{r["heldout_text"]["macro_f1"]:.4f}</td></tr>' for r in history)
    (run/'training_report.html').write_text('<meta charset="utf-8"><title>适配层训练</title><h1>冻结Embedding＋轻量适配层</h1><p>仅合成框监督区域分类/图文适配；本表不是定位F1。best按验证CE选择，同义文本不参与选权重，测试集未使用。</p><table border="1" cellpadding="8"><tr><th>epoch</th><th>验证CE</th><th>验证分类macro-F1</th><th>留出同义文本F1</th></tr>'+rows+'</table>',encoding='utf-8')

def infer(c,bank,run,enc,limit=0,checkpoint='best'):
    import torch
    from src.candidates import generate_windows
    state=torch.load(run/(checkpoint+'.pt'),map_location='cpu',weights_only=False)
    model=make_adapter(c);model.load_state_dict(state['model']);model.eval()
    text=enc.encode(text_entries(bank,'main'),'text','INFER_TEXT');n=len(bank['groups'][0]['main'])
    # Fixed non-calibrated diagnostic score: top margin always shown, not a probability.
    collection=Path(c['real_collection']);original=read(collection/'annotations.json')['images']
    if limit:original=original[:limit]
    out=run/('real_search_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir()
    (out/'boxed').mkdir();records=[];cards=[]
    weight_sha=digest(run/(checkpoint+'.pt'))
    for ix,r in enumerate(original):
        path=collection/r['image']
        if digest(path)!=r['image_sha256']:raise ValueError('Real image SHA mismatch')
        with Image.open(path) as im:
            if im.getexif().get(274,1)!=1:raise ValueError('EXIF mapping required')
            image=im.convert('RGB')
        windows=generate_windows(*image.size)
        entries=[dict(key=dict(sha=r['image_sha256'],crop=crop_box(w.box,image.size,c['context_factor'])),
            load=lambda w=w,image=image:image.crop(crop_box(w.box,image.size,c['context_factor']))) for w in windows]
        v=enc.encode(entries,'image',f'REAL_{ix+1}/{len(original)}')
        with torch.inference_mode():
            fitted=model(torch.tensor(v),torch.tensor(text),n)[0].numpy()*c['temperature']
            raw=(v@text.T).reshape(len(v),len(bank['groups']),n).mean(-1)
        record=dict(image_id=r['image_id'],image_sha256=r['image_sha256'],candidates=len(windows),checkpoint_sha=weight_sha,
                    interpretation='forced_top1_diagnostic_only; no calibrated presence decision; no real F1')
        preview=image.copy();draw=ImageDraw.Draw(preview)
        for key,scores,color in [('baseline',raw,'cyan'),('adapted',fitted,'red')]:
            margin=scores[:,0]-scores[:,1:].max(1);best=int(np.argmax(margin));box=list(windows[best].box)
            record[key]=dict(box_xyxy=box,margin=float(margin[best]),group_scores=scores[best].tolist())
            draw.rectangle(tuple(box),outline=color,width=2)
        name=r['image_id']+'.png';preview.save(out/'boxed'/name)
        cards.append('<article><h3>'+html.escape(r['image_id'])+'</h3><img loading="lazy" src="boxed/'+html.escape(name)+'"><p>青色：未适配；红色：适配后。均为强制最高分候选，不表示确认有目标。</p></article>')
        records.append(record)
        write(out/'predictions.json',records)
        log(run,'REAL_SEARCH',image=ix+1,total=len(original),candidates=len(windows))
        if STOP:raise KeyboardInterrupt()
    (out/'index.html').write_text('<meta charset="utf-8"><title>真实图适配前后</title><style>main{display:grid;grid-template-columns:repeat(auto-fit,minmax(350px,1fr));gap:16px}img{max-width:100%}</style><h1>真实图：未适配与适配后</h1><p>未校准、强制单框诊断；保留所有分数，不自动生成真值。人工框未输入搜索。</p><main>'+''.join(cards)+'</main>',encoding='utf-8')
    write(out/'receipt.json',dict(status='PASS',images=len(records),optimizer_updates=0,encoder_started=enc.started,
        encoder_completed=enc.completed,cache_hits=enc.hits,checkpoint_sha256=weight_sha,real_boxes_used=False))
    log(run,'SEARCH_COMPLETE',gallery=str(out/'index.html'))

def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','train','infer-real'])
    p.add_argument('--config',default=str(ROOT/'config.json'));p.add_argument('--resume');p.add_argument('--run')
    p.add_argument('--limit',type=int,default=0);p.add_argument('--checkpoint',choices=['best','final'],default='best')
    args=p.parse_args();c=load_config(args.config);setup(c);bank=read(ROOT/'text_bank.json')
    if len({len(g['main']) for g in bank['groups']})!=1:raise ValueError('Unequal main prompt counts')
    if len({len(g['heldout']) for g in bank['groups']})!=1:raise ValueError('Unequal heldout prompt counts')
    rows=manifest(c,bank)
    if args.command=='prepare':
        summary={s:sum(r['split']==s for r in rows) for s in ('train','validation','test')}
        log(None,'PREPARED',**summary,groups=len({r['group'] for r in rows}),gpu_forwards=0,
            model_exists=Path(c['model_dir']).is_dir(),training_not_started=True)
        return
    if args.resume:
        if args.command!='train':raise ValueError('Resume applies only to train')
        run=Path(args.resume).resolve()
        if not (run/'last.pt').exists():raise ValueError('No durable last checkpoint')
        frozen=read(run/'frozen_inputs.json')
        if frozen['config']!=c or frozen['bank']!=bank or frozen['rows']!=rows or frozen['code_sha']!=digest(__file__):
            raise ValueError('Frozen inputs/code changed; refusing resume')
    elif args.command=='infer-real':
        if not args.run:raise ValueError('--run required')
        run=Path(args.run).resolve();frozen=read(run/'frozen_inputs.json')
        if frozen['config']!=c or frozen['bank']!=bank or frozen['code_sha']!=digest(__file__):raise ValueError('Inference config/code mismatch')
    else:
        run=ROOT/'runs'/datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f');run.mkdir(parents=True)
        write(run/'frozen_inputs.json',dict(config=c,bank=bank,rows=rows,code_sha=digest(__file__)))
        (run/'app_snapshot.py').write_bytes(Path(__file__).read_bytes())
    lock=acquire(run)
    try:
        if args.resume:
            state=__import__('torch').load(run/'last.pt',map_location='cpu',weights_only=False)
            previous=[json.loads(line) for line in (run/'journal.jsonl').read_text(encoding='utf-8').splitlines()]
            committed=max([int(e['updates'].split('/')[0]) for e in previous if e['stage']=='TRAIN']+[0])
            if committed>state['step']:
                raise ValueError('Journal has updates newer than last checkpoint. Automatic replay is forbidden; inspect failure evidence.')
            if (run/'completion_receipt.json').exists():raise ValueError('Training already complete; refusing resume')
        log(run,'VERIFY_LOCAL_MODEL',note='SHA check; no download or optimizer update')
        context=cache_context(c)
        saved=run/'encoder_context.json'
        if saved.exists() and read(saved)!=context:raise ValueError('Encoder source/weights changed')
        write(saved,context)
        enc=CachedEncoder(c,run,context)
        if args.command=='train':training(c,bank,rows,run,enc,bool(args.resume))
        else:infer(c,bank,run,enc,args.limit,args.checkpoint)
    except KeyboardInterrupt:
        log(run,'INTERRUPTED',note='Completed caches preserved. Training resumes from last durable checkpoint; no automatic restart.')
    except Exception as e:
        write(run/('failure_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S')+'.json'),dict(error=str(e),traceback=traceback.format_exc()))
        raise
    finally:
        lock.unlink()

def request_stop(signum,frame):
    global STOP
    STOP=True
    print('Stop requested: finishing current batch, saving durable state. Do not press again.',flush=True)

if __name__=='__main__':
    signal.signal(signal.SIGINT,request_stop)
    main()
