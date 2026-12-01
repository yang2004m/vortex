"""Bounded frozen inference on a preselected real-image development preview. No real F1."""
from pathlib import Path
from datetime import datetime,timezone
import argparse
import hashlib
import html
import json
import time
import gc
import os
import shutil
import numpy as np
import torch
from PIL import Image,ImageDraw,ImageFont
from common import ROOT,read,write,sha,append,utc
from models import MobileEncoder,QwenEncoder,LocalizationHead,decode
from run_all import single_run_lock

def state_digest(module):
    h=hashlib.sha256()
    for key,tensor in module.state_dict().items():
        h.update(key.encode())
        h.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()

def original_box(box,width,height):
    a=np.asarray(box,dtype=float)*np.array([width,height,width,height])/440
    assert np.isfinite(a).all()
    return a.tolist()

def annotate(image,box,draw_box):
    out=image.convert('RGB').copy()
    if draw_box:
        ImageDraw.Draw(out).rectangle(tuple(box),outline=(255,166,50),width=3)
    return out

def heat_overlay(image,prob):
    # A fixed [0,1] display scale across all images/models. Never normalize each image by its own peak.
    w,h=image.size
    alpha=np.asarray(Image.fromarray(prob.astype('float32'),mode='F').resize((w,h),Image.Resampling.BILINEAR)).clip(0,1)
    colors=np.array([[22,28,70],[16,106,180],[42,190,160],[248,210,55],[230,65,35]],dtype=float)
    knots=np.linspace(0,1,len(colors))
    colored=np.stack([np.interp(alpha,knots,colors[:,i]) for i in range(3)],axis=-1)
    original=np.asarray(image.convert('RGB'),dtype=float)
    result=.62*original+.38*colored
    return Image.fromarray(np.clip(result,0,255).astype('uint8'))

def finish_gallery(out,selection,all_results):
    by_arm={a:{r['id']:r for r in records} for a,records in all_results.items()}
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',14)
    records=selection['records']
    for page_index in range(4):
        page=Image.new('RGB',(900,70+5*335),(22,25,31))
        d=ImageDraw.Draw(page)
        d.text((12,10),f'真实极光 第{page_index+1}/4页：原图 / Qwen / MobileNet',font=font,fill='white')
        d.text((12,35),'橙框为固定阈值输出；未使用人工框提示或自动判定正确性。',font=font,fill='white')
        for row,r in enumerate(records[page_index*5:(page_index+1)*5]):
            for col,arm in enumerate([None,'qwen','mobilenet']):
                rel=r['input_copy'] if arm is None else by_arm[arm][r['id']]['box_image']
                im=Image.open(out/rel).convert('RGB').resize((300,300))
                x=col*300; y=70+row*335
                page.paste(im,(x,y))
                label=f"{r['preview_index']:02d} {r['filename']}" if arm is None else f"{arm}: {'有框' if by_arm[arm][r['id']]['output_present'] else '无框'}  score={by_arm[arm][r['id']]['top_candidate']['score']:.3f}"
                d.text((x+5,y+303),label,font=font,fill='white')
        page.save(out/f'全部20张对照_{page_index+1}.png')
    # Fixed diagnostic display IDs, chosen by acquisition brightness stratification, not prediction success.
    chosen=[r for r in records if r['preview_index'] in [1,10,14,20]]
    page=Image.new('RGB',(900,70+len(chosen)*335),(22,25,31))
    d=ImageDraw.Draw(page)
    d.text((12,10),'真实迁移预览：原图 / Qwen固定阈值框 / 定位响应',font=font,fill='white')
    d.text((12,35),'热图采用所有图统一的0—1色标；响应不是人工真值或分割结果。',font=font,fill='white')
    for row,r in enumerate(chosen):
        q=by_arm['qwen'][r['id']]
        for col,rel in enumerate([r['input_copy'],q['box_image'],q['heatmap_image']]):
            x=col*300; y=70+row*335
            page.paste(Image.open(out/rel).convert('RGB').resize((300,300)),(x,y))
            label=f"{r['preview_index']:02d} {r['filename']}" if col==0 else (f"{'有框' if q['output_present'] else '无框'} score={q['top_candidate']['score']:.3f}" if col==1 else '固定色标定位响应')
            d.text((x+5,y+303),label,font=font,fill='white')
    page.save(out/'真实迁移_四例预览.png')
    cards=[]
    for r in records:
        q=by_arm['qwen'][r['id']]; m=by_arm['mobilenet'][r['id']]
        old_choice='有目标' if r['human_decision']=='target_present' else '无目标'
        qstatus='输出1框' if q['output_present'] else '当前阈值无框'
        mstatus='输出1框' if m['output_present'] else '当前阈值无框'
        cards.append(f'''<article data-q="{int(q['output_present'])}"><h2>{r['preview_index']:02d} · {html.escape(r['filename'])}</h2>
<p>既有人工选择：{old_choice}；这里只作核查背景信息，不自动判正确或计算F1。</p>
<div class="panels"><figure><img src="{r['input_copy']}" loading="lazy"><figcaption>原图</figcaption></figure>
<figure><img class="qbox" src="{q['box_image']}" data-normal="{q['box_image']}" data-candidate="{q['candidate_image']}" loading="lazy"><figcaption>Qwen：{qstatus}，最高分{q['top_candidate']['score']:.4f}</figcaption></figure>
<figure><img src="{q['heatmap_image']}" loading="lazy"><figcaption>Qwen定位响应（统一0—1色标）</figcaption></figure></div>
<details><summary>展开MobileNet对照：{mstatus}，最高分{m['top_candidate']['score']:.4f}</summary>
<div class="panels"><figure><img src="{m['box_image']}" loading="lazy"><figcaption>MobileNet固定阈值输出</figcaption></figure><figure><img src="{m['heatmap_image']}" loading="lazy"><figcaption>MobileNet定位响应</figcaption></figure></div></details></article>''')
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>20张真实极光迁移核查</title>
<style>body{max-width:1450px;margin:25px auto;padding:20px;background:#111820;color:#eee;font:17px system-ui}article{margin:28px 0;padding:18px;background:#1d2733;border-radius:12px}.panels{display:flex;flex-wrap:wrap;gap:14px}figure{margin:0;flex:1;min-width:240px;max-width:440px}img{width:100%;height:auto}figcaption{padding:8px}summary{cursor:pointer;padding:14px;color:#aed}select,label{margin:8px}a{color:#9df}.toolbar{position:sticky;top:0;background:#111e;padding:12px;z-index:2}p{line-height:1.6}.scale{background:linear-gradient(90deg,rgb(22,28,70),rgb(16,106,180),rgb(42,190,160),rgb(248,210,55),rgb(230,65,35));height:20px;width:300px}</style>
<h1>20张真实极光：固定模型迁移核查</h1><p>使用本组合成验证集选定的权重和各自阈值。没有真实微调，没有框提示，不计算真实定位F1。每图最多输出1框；没有框也保留。分数未经真实域校准。</p>
<p>响应图是定位头14×14网格的sigmoid响应插值，不是Qwen语言解释、CAM归因或目标分割。所有图统一色标：</p><div class="scale"></div><p>0　　0.25　　0.5　　0.75　　1</p>
<div class="toolbar"><label>显示<select id="filter"><option value="all">全部20张</option><option value="1">Qwen有输出框</option><option value="0">Qwen无输出框</option></select></label><label><input id="low" type="checkbox">显示Qwen最高分候选框，包括低于阈值者（仅诊断）</label><a href="predictions_qwen.json">Qwen原始预测</a> · <a href="predictions_mobilenet.json">MobileNet原始预测</a></div>
'''+''.join(cards)+'''<script>const filter=document.querySelector('#filter');filter.onchange=()=>document.querySelectorAll('article').forEach(a=>a.hidden=filter.value!=='all'&&a.dataset.q!==filter.value);document.querySelector('#low').onchange=e=>document.querySelectorAll('.qbox').forEach(im=>im.src=e.target.checked?im.dataset.candidate:im.dataset.normal);</script></html>'''
    (out/'真实极光20张核查.html').write_text(page,encoding='utf-8')

def execute(out):
    selection=read(out/'selection_manifest.json')
    run=Path(selection['model_run'])
    config=read(run/'resolved_config.json')
    started=time.monotonic()
    assert torch.cuda.is_available()
    device=torch.device('cuda:0')
    free,_=torch.cuda.mem_get_info()
    assert free>=2*1024**3
    assert shutil.disk_usage(out).free>=20*1024**3
    # Verify the exact code used for the trained head/encoder interface, not a later model replacement.
    assert sha(ROOT/'models.py')==sha(run/'source/models.py')
    for file in ['real_inference_preview.py','models.py','common.py']:
        shutil.copy2(ROOT/file,out/'source'/file)
    assert original_box([44,88,220,330],880,440)==[88.,88.,440.,330.]
    results={}
    receipts={}
    for arm in ['mobilenet','qwen']:
        assert time.monotonic()-started<1800
        assert not (out/f'predictions_{arm}.json').exists(),'do not replay an existing completed arm'
        summary=read(run/arm/'summary.json')
        assert sha(run/arm/'best.pt')==summary['checkpoint_sha256']
        torch.cuda.reset_peak_memory_stats()
        encoder=MobileEncoder(device,ROOT/'assets') if arm=='mobilenet' else QwenEncoder(config['qwen_model_path'],device)
        source_encoder=read(run/arm/'encoder_receipt.json')
        if arm=='qwen':
            assert encoder.receipt['loaded_vision_tensor_sha256']==source_encoder['loaded_vision_tensor_sha256']
        else:
            assert encoder.receipt['weights_sha256']==source_encoder['weights_sha256']
        checkpoint=torch.load(run/arm/'best.pt',map_location='cpu',weights_only=False)
        head=LocalizationHead(encoder.channels,config['head_initialization_seed'])
        head.load_state_dict(checkpoint['head'],strict=True)
        head=head.to(device).eval().requires_grad_(False)
        before=state_digest(head)
        threshold=checkpoint['state']['threshold']
        assert threshold==summary['test']['score_threshold']
        arm_results=[]
        for r in selection['records']:
            assert time.monotonic()-started<1800
            p=out/r['input_copy']
            assert sha(p)==r['sha256']
            with Image.open(p) as source:
                image=source.convert('RGB')
            w,h=image.size
            with torch.inference_mode():
                feature=encoder.encode([image],config['image_size'])
                # Training heads consumed float16 feature caches for both encoder branches.
                obj,raw=head(feature.half().float())
                candidate=decode(obj,raw)[0]
                prob=obj.sigmoid()[0,0].float().cpu().numpy()
            candidate['xyxy']=original_box(candidate['xyxy'],w,h)
            present=candidate['score']>=threshold
            prefix=f"images/{r['id']}_{arm}"
            annotate(image,candidate['xyxy'],present).save(out/f'{prefix}_boxes.png')
            annotate(image,candidate['xyxy'],True).save(out/f'{prefix}_candidate.png')
            heat_overlay(image,prob).save(out/f'{prefix}_response.png')
            np.savez_compressed(out/f'{prefix}_raw.npz',objectness_logits=obj[0,0].float().cpu().numpy(),
                objectness_sigmoid=prob,raw_box_tensor=raw[0].float().cpu().numpy())
            item={'id':r['id'],'preview_index':r['preview_index'],'filename':r['filename'],
                'image_sha256':r['sha256'],'original_width':w,'original_height':h,
                'score_threshold':threshold,'top_candidate':candidate,'output_present':present,
                'output_boxes':[candidate['xyxy']] if present else [],
                'box_image':f'{prefix}_boxes.png','candidate_image':f'{prefix}_candidate.png',
                'heatmap_image':f'{prefix}_response.png','raw_maps':f'{prefix}_raw.npz',
                'human_decision_for_display_only':r['human_decision'],'semantic_correctness':'pending_user_review'}
            arm_results.append(item)
            append(out/'journal.jsonl',{'event':'frozen_inference','arm':arm,'image_id':r['id'],
                'encoder_forward_images':len(arm_results),'head_forward_images':len(arm_results),
                'new_optimization':0,'score':candidate['score'],'output_present':present})
            print(f"{arm}: {r['preview_index']:02d}/20, score={candidate['score']:.4f}, output={present}",flush=True)
        assert before==state_digest(head),'head state changed during inference'
        write(out/f'predictions_{arm}.json',arm_results)
        receipts[arm]={'checkpoint_sha256':sha(run/arm/'best.pt'),'checkpoint_selected_update':checkpoint['state']['updates'],
            'encoder_receipt':encoder.receipt,'head_state_sha256_before_and_after':before,
            'encoder_forward_images':20,'head_forward_images':20,'new_optimization':0,
            'score_threshold':threshold,'output_images':sum(r['output_present'] for r in arm_results),
            'no_output_images':sum(not r['output_present'] for r in arm_results),
            'peak_torch_allocated_mib':torch.cuda.max_memory_allocated()/1024**2,
            'raw_model_output_scope':'single top candidate, original continuous xyxy, fixed source validation threshold'}
        write(out/f'receipt_{arm}.json',receipts[arm])
        results[arm]=arm_results
        del encoder,head,checkpoint,feature,obj,raw
        gc.collect();torch.cuda.empty_cache()
    finish_gallery(out,selection,results)
    assert sum(p.stat().st_size for p in out.rglob('*') if p.is_file())<512*1024**2
    write(out/'completion_receipt.json',{'utc':utc(),'source_run':str(run),'new_real_training_updates':0,
        'new_optimization':0,'arms':receipts,'human_boxes_used_for_input_or_crop':False,
        'real_localization_f1_computed':False,'selection_manifest_sha256':sha(out/'selection_manifest.json'),
        'elapsed_seconds':time.monotonic()-started,'scope':'fixed preselected development preview; not independent test or real-domain calibration',
        'output_sha256':{p.name:sha(p) for p in out.glob('predictions_*.json')}})
    (out/'说明.md').write_text('''# 真实极光固定模型迁移预览

固定选20张已有人工作出选择的真实图，14张原审查选择有目标、6张选择无目标；按整图明暗分布选取，来自20个记录日期，避开8张已知合成设计参考图。属于开发预览，不是封存测试。没有根据本次预测再替换图片。

使用本次合成验证集选择的权重和各模型独立选出的阈值，确切更新数和阈值见receipt_mobilenet.json与receipt_qwen.json。全图直接输入、448×448、与训练特征缓存相同的精度处理；人工框不输入、不裁剪、不调整预测。每张最多1框，不能据此评估多目标完整发现。

定位响应为新增定位头的14×14 objectness sigmoid插值图，统一0—1色标，无逐图归一化。它不是语言解释、CAM因果归因或分割掩膜；分数不是经真实域校准的概率。网页可以查看固定阈值框，也可以勾选仅供诊断的低分最高候选；两者不要混淆。

所有空输出、原始候选、原图连续坐标、分数和原始响应网格均保存。这里不计算真实定位F1、IoU命中、TP/FP/FN，不按旧框自动判正确性。旧记录的approved_complete保留为来源状态，不将它当作撤销用户此前对漏标的疑虑。

本批无微调、无优化，也没有重新运行旧实验。两种编码器各20张前向，定位头各20张前向；教师学生真实域接力尚未训练。
''',encoding='utf-8')
    print(json.dumps({'preview':str(out),'outputs':{a:r['output_images'] for a,r in receipts.items()},'new_optimization':0},ensure_ascii=False))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--preview')
    ap.add_argument('--managed-parent-pid',type=int)
    args=ap.parse_args()
    out=Path(args.preview) if args.preview else Path(read(ROOT/'latest_real_preview.json')['preview'])
    from contextlib import nullcontext
    if args.managed_parent_pid:
        assert os.getppid()==args.managed_parent_pid
        assert read(ROOT/'active_run.lock')['pid']==args.managed_parent_pid
    with (nullcontext() if args.managed_parent_pid else single_run_lock()):
        assert not (out/'completion_receipt.json').exists(),'already complete; no replay'
        try: execute(out)
        except BaseException as e:
            write(out/'failure.json',{'utc':utc(),'exception_type':type(e).__name__,'message':str(e),
                'automatic_replay':False,'completed_arm_receipts':[p.name for p in out.glob('receipt_*.json')]})
            raise

if __name__=='__main__':main()
