"""Read-only real-image comparison. No GT access during encoding/search, zero updates."""
import argparse, datetime, html, json, math, signal, time, traceback
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageOps
import app

TITLES={
    'baseline':'未适配＋S形文本',
    'adapted':'适配后＋S形文本',
    'paraphrase':'适配后＋留出同义文本',
    'arc_query':'适配后＋改为寻找普通弧带',
}
COLORS={'baseline':'#00a8c6','adapted':'#ec3e40','paraphrase':'#9c59c8','arc_query':'#ee9d24'}

def overlap(a,b):
    area=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return area/max(1e-12,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-area)

def page(out,records,total):
    cards=[]
    for r in records:
        panels=[]
        for key,title in TITLES.items():
            v=r[key]
            panels.append('<figure><figcaption style="color:'+COLORS[key]+'">'+title+'</figcaption><img loading="lazy" src="'+r['image_id']+'/'+key+'.jpg"><p>形态差分 '+f'{v["margin"]:.4f}'+'<br>框 '+html.escape(str(v['box_xyxy']))+'</p></figure>')
        detail='<details><summary>匹配文本、组分与前5候选</summary><pre>'+html.escape(json.dumps(r,ensure_ascii=False,indent=2))+'</pre></details>'
        cards.append('<article><h2>'+html.escape(r['image_id'])+'</h2><div class="panels">'+''.join(panels)+'</div>'+detail+'</article>')
    content='''<!doctype html><meta charset="utf-8"><title>真实极光：适配与文本作用</title>
<style>body{font-family:Segoe UI,Microsoft YaHei,sans-serif;margin:24px;background:#f3f5f8;color:#203044}header,article{background:white;padding:20px;border-radius:10px;margin-bottom:20px}.panels{display:grid;grid-template-columns:repeat(4,minmax(180px,1fr));gap:14px}figure{margin:0}img{width:100%}figcaption{font-weight:bold;margin-bottom:8px}p{font-size:13px;line-height:1.6}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}@media(max-width:900px){.panels{grid-template-columns:repeat(2,1fr)}}</style>
<header><h1>真实极光：轻量适配层与文本作用</h1><p>所有列使用相同原图、相同固定窗口。前三列寻找S形，第四列故意改为寻找普通弧带；第四列不同并不等于前三列准确。红框代表模型输出，未使用人工框参与搜索。</p><p>未校准的强制top1诊断：每张均显示一个最高分候选，分数不是概率；没有自动判断真伪，也没有计算真实定位F1。留出同义文本未参与训练。训练仅用简单合成图，因此真实域效果必须人工审查。</p>'''
    content+=f'<p>已完成 {len(records)}/{total} 张。正在运行时请刷新页面。原始预测见 predictions.json；文件SHA和真实计数见 receipt.json。</p></header>'
    (out/'index.html').write_text(content+''.join(cards),encoding='utf-8')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True)
    parser.add_argument('--limit',type=int,default=8);args=parser.parse_args()
    c=app.load_config(app.ROOT/'config.json');app.setup(c)
    import torch
    from src.candidates import generate_windows
    torch.set_num_threads(4)
    run=Path(args.run).resolve();frozen=app.read(run/'frozen_inputs.json')
    if frozen['config']!=c or frozen['code_sha']!=app.digest(app.ROOT/'app.py'):
        raise ValueError('Training configuration/code mismatch')
    receipt=app.read(run/'completion_receipt.json')
    if receipt['status']!='PASS' or receipt['adapter_updates']!=receipt['planned_updates']:
        raise ValueError('Training not complete')
    checkpoint=run/'best.pt'
    if app.digest(checkpoint)!=receipt['best_sha256']:raise ValueError('Checkpoint SHA mismatch')
    bank=frozen['bank'];state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    model=app.make_adapter(c);model.load_state_dict(state['model']);model.eval()
    out=run/('real_text_comparison_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir()
    lock=app.acquire(out);enc=None;records=[]
    try:
        context=app.cache_context(c)
        if context!=app.read(run/'encoder_context.json'):raise ValueError('Frozen encoder context mismatch')
        enc=app.CachedEncoder(c,out,context)
        text=enc.encode(app.text_entries(bank,'main'),'text','TEXT_MAIN')
        held=enc.encode(app.text_entries(bank,'heldout'),'text','TEXT_PARAPHRASE')
        main_n=len(bank['groups'][0]['main']);held_n=len(bank['groups'][0]['heldout'])
        raw_records=app.read(Path(c['real_collection'])/'annotations.json')['images']
        # Interleave the two batches by stable IDs, independent of output or annotations.
        batches={}
        for r in raw_records:batches.setdefault(r['batch'],[]).append(r)
        lists=[sorted(v,key=lambda r:r['image_id']) for k,v in sorted(batches.items())]
        selected=[]
        for i in range(max(map(len,lists))):
            for values in lists:
                if i<len(values):
                    r=values[i]
                    selected.append({k:r[k] for k in ('image_id','image','image_sha256')})
        if args.limit:selected=selected[:args.limit]
        app.write(out/'frozen_inputs.json',dict(images=selected,config=c,bank=bank,
            code_sha256=app.digest(__file__),checkpoint_sha256=app.digest(checkpoint),encoder=context,
            variants=TITLES,ground_truth_used=False,selection='stable ID interleaved batches; no shape or score selection'))
        page(out,records,len(selected));started=time.monotonic()
        for index,r in enumerate(selected):
            if app.STOP:raise KeyboardInterrupt()
            image_path=Path(c['real_collection'])/r['image']
            if app.digest(image_path)!=r['image_sha256']:raise ValueError('Image SHA mismatch')
            with Image.open(image_path) as source:
                if source.getexif().get(274,1)!=1:raise ValueError('EXIF coordinates require explicit conversion')
                image=source.convert('RGB')
            windows=generate_windows(*image.size)
            entries=[dict(key=dict(sha=r['image_sha256'],crop=app.crop_box(w.box,image.size,c['context_factor'])),
                load=lambda w=w:image.crop(app.crop_box(w.box,image.size,c['context_factor']))) for w in windows]
            vectors=enc.encode(entries,'image',f'REAL_{index+1}/{len(selected)}')
            with torch.inference_mode():
                fitted=model(torch.tensor(vectors),torch.tensor(text),main_n)[0].numpy()*c['temperature']
                synonyms=model(torch.tensor(vectors),torch.tensor(held),held_n)[0].numpy()*c['temperature']
            raw=(vectors@text.T).reshape(len(windows),len(bank['groups']),main_n).mean(-1)
            record=dict(image_id=r['image_id'],image_sha256=r['image_sha256'],size=list(image.size),candidates=len(windows))
            image_out=out/r['image_id'];image_out.mkdir();image.save(image_out/'original.jpg',quality=94)
            for key,scores,target in [('baseline',raw,0),('adapted',fitted,0),('paraphrase',synonyms,0),('arc_query',fitted,1)]:
                negative=[j for j in range(len(bank['groups'])) if j!=target]
                margin=scores[:,target]-scores[:,negative].max(1)
                order=np.argsort(-margin,kind='stable');best=int(order[0]);box=list(windows[best].box)
                source_text=held if key=='paraphrase' else text
                with torch.inference_mode():
                    vv=model.image(torch.tensor(vectors[best:best+1])) if key!='baseline' else torch.tensor(vectors[best:best+1])
                    tt=model.text(torch.tensor(source_text)) if key!='baseline' else torch.tensor(source_text)
                    individual=(vv@tt.T)[0].numpy()
                flat=[t for g in bank['groups'] for t in g['heldout' if key=='paraphrase' else 'main']]
                record[key]=dict(box_xyxy=box,candidate_id=windows[best].candidate_id,
                    target_group=bank['groups'][target]['id'],margin=float(margin[best]),
                    group_scores={g['id']:float(scores[best,j]) for j,g in enumerate(bank['groups'])},
                    closest_text=flat[int(np.argmax(individual))],
                    top_candidates=[dict(box_xyxy=list(windows[int(i)].box),margin=float(margin[i])) for i in order[:5]])
                preview=image.copy();ImageDraw.Draw(preview).rectangle(tuple(box),outline=COLORS[key],width=3)
                preview.save(image_out/(key+'.jpg'),quality=94)
            # Model-vs-model overlaps are NOT ground-truth IoU or accuracy.
            record['model_box_overlap_only']={k:overlap(record['adapted']['box_xyxy'],record[k]['box_xyxy']) for k in ('baseline','paraphrase','arc_query')}
            np.savez_compressed(image_out/'candidate_scores.npz',boxes=np.asarray([w.box for w in windows]),baseline=raw,adapted=fitted,paraphrase=synonyms)
            records.append(record);app.write(out/'predictions.json',records);page(out,records,len(selected))
            elapsed=time.monotonic()-started
            app.log(out,'REAL_IMAGE_COMPLETE',done=index+1,total=len(selected),candidates=len(windows),
                eta_seconds=round(elapsed/(index+1)*(len(selected)-index-1)),gallery=str(out/'index.html'))
        changes={key:sum(r['adapted']['candidate_id']!=r[key]['candidate_id'] for r in records) for key in ('baseline','paraphrase','arc_query')}
        app.log(out,'COMPLETE',images=len(records),updates=0,gallery=str(out/'index.html'))
        files={str(p.relative_to(out)):app.digest(p) for p in out.rglob('*') if p.is_file()}
        app.write(out/'receipt.json',dict(status='PASS',images=len(records),optimizer_updates=0,
            encoder_started=enc.started,encoder_completed=enc.completed,cache_hits=enc.hits,
            changed_box_counts_vs_adapted=changes,ground_truth_used=False,real_localization_metrics_computed=False,
            limitation='Text response is not proof of semantic accuracy. Forced top1, no calibrated rejection.',files_sha256=files))
    except BaseException as e:
        app.write(out/'failure.json',dict(error=str(e),traceback=traceback.format_exc(),completed_images=len(records),
            started=enc.started if enc else 0,completed=enc.completed if enc else 0,optimizer_updates=0))
        raise
    finally:
        if enc is not None:enc.release()
        lock.unlink()

if __name__=='__main__':
    signal.signal(signal.SIGINT,app.request_stop)
    main()
