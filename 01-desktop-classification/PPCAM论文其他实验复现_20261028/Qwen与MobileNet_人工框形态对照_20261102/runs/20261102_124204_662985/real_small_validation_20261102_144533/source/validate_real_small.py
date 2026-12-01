"""Fixed-model small real validation. Partial annotations: observed recall, no full-image F1."""
from pathlib import Path
from datetime import datetime,timezone
import sys,os,json,shutil,hashlib,argparse,time,traceback,csv,html
import numpy as np
from PIL import Image,ImageDraw,ImageFont
RUN=Path(__file__).resolve().parents[1];ROOT=RUN.parents[1]
sys.path.insert(0,str(ROOT))
from common import read,write,sha,utc,append
KNOWN_DESIGN_IDS={'I1e46d724d28c76aa3034','Icefe37274e70e08382c3','I4d0108cedaf2554bdb9c','I110129396ff7146d44c8',
    'I4b6a09cd6010c562bc9b','I424dd19594fc9fa2b3bb','I43feb11c52dec2feb7be','I841b12858dfd891f15a3'}

def prepare():
    scope=ROOT.parent/'review/automatic_annotation_321_20261101/scope_220'
    source=read(scope/'data/manifest.json')
    old=read(RUN/'real_preview/selection_manifest.json')['records']
    viewed=read(ROOT.parent/'review/流场涡旋合成_20261102/human_box_analysis_20261102_114816/view_selection.json')
    parents=read(RUN/'dataset/manifest.json')['parent_source_records']
    excluded=KNOWN_DESIGN_IDS|{r['id'] for r in old}|{r['image_id'] for r in viewed}|{r['image_id'] for r in parents}
    excluded_dates={r['filename'][1:9] for r in parents}
    pool=[]
    for r in source['records']:
        if r['id'] in excluded or r['filename'][1:9] in excluded_dates:continue
        files=sorted((scope/'human_reviews'/r['id']).glob('revision_*.json'))
        if not files:continue
        review=read(files[-1])
        if review['status']!='approved_complete' or review['decision'] not in ['target_present','no_target']:continue
        if review['decision']=='target_present' and (len(review['boxes'])!=1 or review['boxes'][0]['certainty']!='clear'):continue
        if review['decision']=='no_target' and review['boxes']:continue
        p=Path(r['image_path']);assert sha(p)==r['sha256']==review['source_sha256']
        with Image.open(p) as im:
            assert im.size==(440,440)
            a=np.array(im.convert('L'))
        yy,xx=np.mgrid[:440,:440];field=np.hypot(xx-219.5,yy-219.5)<211.2
        pool.append({**r,'review_path':str(files[-1]),'review_sha256':sha(files[-1]),'human_decision':review['decision'],
            'known_boxes':[b['xyxy'] for b in review['boxes']],'whole_fov_p90':float(np.percentile(a[field],90)),
            'recorded_date':r['filename'][1:9],'annotation_completeness':'not reconfirmed; possible missing targets'})
    selected=[];used_dates=set()
    for decision,number in [('no_target',10),('target_present',20)]:
        candidates=sorted([r for r in pool if r['human_decision']==decision],key=lambda r:(r['whole_fov_p90'],r['id']))
        for rank in np.linspace(0,len(candidates)-1,number).round().astype(int):
            for i in sorted(range(len(candidates)),key=lambda i:(abs(i-rank),i)):
                r=candidates[i]
                if r['recorded_date'] not in used_dates:break
            else:raise RuntimeError('not enough distinct dates for prespecified sample')
            selected.append(r);used_dates.add(r['recorded_date'])
    selected.sort(key=lambda r:(r['human_decision']!='target_present',r['whole_fov_p90'],r['id']))
    assert len(selected)==len({r['id'] for r in selected})==len(used_dates)==30
    out=RUN/datetime.now().strftime('real_small_validation_%Y%m%d_%H%M%S');out.mkdir(exist_ok=False)
    for s in ['inputs','source_reviews','source','images']:(out/s).mkdir()
    for i,r in enumerate(selected,1):
        r['preview_index']=i;r['input_copy']=f"inputs/{r['id']}.jpg"
        shutil.copy2(r['image_path'],out/r['input_copy']);shutil.copy2(r['review_path'],out/'source_reviews'/f"{r['id']}.json")
    for p in [Path(__file__),ROOT/'models.py',ROOT/'metrics.py']:shutil.copy2(p,out/'source'/p.name)
    config={'score_thresholds':{a:read(RUN/a/'summary.json')['test']['score_threshold'] for a in ['mobilenet','qwen']},
        'checkpoint_sha256':{a:sha(RUN/a/'best.pt') for a in ['mobilenet','qwen']},'iou_match_threshold':.5,
        'whole_image_input':True,'real_finetuning':False,'threshold_calibration_on_real':False,
        'max_hours':.5,'max_output_mib':512,'min_free_gib':20,'metric':'known-annotation recall only; unmatched outputs unverified, no real precision or F1'}
    write(out/'protocol.json',config)
    write(out/'selection_manifest.json',{'records':selected,'created_utc':utc(),'fixed_before_new_forward':True,
        'selection_policy':'20 single-clear-box positives and10 existing no-target reviews; whole-field brightness coverage, unique recorded dates; no model scores used',
        'excluded_previous_20_ids':[r['id'] for r in old],'excluded_design_ids':sorted(excluded),'excluded_synthesis_parent_dates':sorted(excluded_dates),
        'source_manifest_sha256':sha(scope/'data/manifest.json'),'real_training_updates':0,'dataset_role':'small development validation, not sealed independent test',
        'event_identity_note':'dates are a coarse proxy, not independently verified physical events','metric_boundary':'missing labels possible; unmatched prediction is pending review, not automatically FP'})
    sheet=Image.new('RGB',(1100,40+6*248),(22,25,31));d=ImageDraw.Draw(sheet);font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',13)
    d.text((10,8),'推理前固定30张：前20张已有单框，后10张原人工记录无目标；可能漏标',font=font,fill='white')
    for i,r in enumerate(selected):
        with Image.open(out/r['input_copy']) as im:im=im.convert('RGB').resize((220,220))
        x=(i%5)*220;y=40+(i//5)*248;sheet.paste(im,(x,y));d.text((x+4,y+222),f"{i+1:02d} {r['filename']}",font=font,fill='white')
    sheet.save(out/'推理前固定30张.png')
    write(RUN/'latest_real_small_validation.json',{'output':str(out),'phase':'fixed before inference','selection_sha256':sha(out/'selection_manifest.json')})
    print(json.dumps({'output':str(out),'images':30,'known_boxes':20,'recorded_dates':30,'protocol':config},ensure_ascii=False),flush=True)

def observed_matches(candidates,boxes):
    from metrics import iou_matrix
    from scipy.optimize import linear_sum_assignment
    matrix=iou_matrix(candidates,boxes)
    if not matrix.size:return [],matrix.tolist()
    valid=matrix>=.5;weight=valid*(min(matrix.shape)+1)+matrix*valid
    rows,cols=linear_sum_assignment(-weight)
    return [{'prediction_index':int(i),'annotation_index':int(j),'iou':float(matrix[i,j])} for i,j in zip(rows,cols) if valid[i,j]],matrix.tolist()

def finish(out,selection,results,receipts):
    summaries={};details={}
    for arm,rows in results.items():
        count_boxes=sum(len(r['known_boxes']) for r in rows);matched=sum(len(r['observed_matches']) for r in rows)
        summaries[arm]={'images':len(rows),'known_annotation_boxes':count_boxes,'matched_known_boxes_at_iou_0_5':matched,
            'known_annotation_recall':matched/count_boxes if count_boxes else None,
            'known_boxes_not_matched':count_boxes-matched,'output_images':sum(r['output_present'] for r in rows),
            'empty_output_images':sum(not r['output_present'] for r in rows),'unmatched_predictions_pending_review':sum(r['unmatched_output_count'] for r in rows),
            'outputs_on_existing_no_target_reviews':sum(r['output_present'] and r['human_decision']=='no_target' for r in rows),
            'score_threshold':receipts[arm]['threshold'],'precision':None,'f1':None,
            'not_reported_reason':'annotation completeness not reconfirmed; unmatched outputs not treated as false positives',
            'new_real_optimization':0}
        details[arm]={r['id']:r for r in rows}
    write(out/'observed_annotation_summary.json',summaries)
    with (out/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['model','known_boxes','matched_known_boxes_IoU0.5','known_annotation_recall','output_images','empty_outputs','unmatched_outputs_pending_review','threshold','real_F1'])
        for a,s in summaries.items():w.writerow([a,s['known_annotation_boxes'],s['matched_known_boxes_at_iou_0_5'],s['known_annotation_recall'],s['output_images'],s['empty_output_images'],s['unmatched_predictions_pending_review'],s['score_threshold'],'not_identifiable_with_incomplete_labels'])
    cards=[];font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',13)
    for page in range(6):
        sheet=Image.new('RGB',(900,55+5*330),(22,25,31));d=ImageDraw.Draw(sheet)
        d.text((12,10),f'新真实30张 {page+1}/6页：原图 / Qwen / MobileNet；青色已有框，橙色模型框',font=font,fill='white')
        for j,r in enumerate(selection['records'][page*5:page*5+5]):
            for col,arm in enumerate([None,'qwen','mobilenet']):
                rel=r['input_copy'] if arm is None else details[arm][r['id']]['comparison_image']
                with Image.open(out/rel) as im:sheet.paste(im.convert('RGB').resize((300,300)),(col*300,55+j*330))
                label=f"{r['preview_index']:02d} {r['filename']}" if arm is None else f"{arm} {'有输出' if details[arm][r['id']]['output_present'] else '无框'}"
                d.text((col*300+5,55+j*330+303),label,font=font,fill='white')
        sheet.save(out/f'对照_{page+1}.png')
    for r in selection['records']:
        q=details['qwen'][r['id']];m=details['mobilenet'][r['id']]
        panels=[]
        for label,rel in [('原图',r['input_copy']),('Qwen：已有框+预测',q['comparison_image']),('MobileNet：已有框+预测',m['comparison_image'])]:
            panels.append(f'<figure><img loading="lazy" src="{rel}"><figcaption>{label}</figcaption></figure>')
        cards.append(f'<article><h2>{r["preview_index"]:02d} · {html.escape(r["filename"])}</h2><p>已有标注{len(r["known_boxes"])}框；Qwen匹配{len(q["observed_matches"])}个，MobileNet匹配{len(m["observed_matches"])}个。未匹配预测待人工核查。</p><div class="panels">'+''.join(panels)+f'</div><details><summary>统一0—1色标定位响应</summary><div class="panels"><figure><img loading="lazy" src="{q["response_image"]}"><figcaption>Qwen</figcaption></figure><figure><img loading="lazy" src="{m["response_image"]}"><figcaption>MobileNet</figcaption></figure></div></details></article>')
    table=''.join(f'<tr><td>{a}</td><td>{s["matched_known_boxes_at_iou_0_5"]}/{s["known_annotation_boxes"]}</td><td>{s["known_annotation_recall"]:.2%}</td><td>{s["output_images"]}/30</td><td>{s["score_threshold"]}</td></tr>' for a,s in summaries.items())
    page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><style>body{background:#111820;color:#eee;font:17px system-ui;max-width:1450px;margin:25px auto;padding:15px}article{background:#1d2936;margin:25px 0;padding:15px}.panels{display:flex;gap:12px;flex-wrap:wrap}figure{margin:0;max-width:440px;min-width:230px;flex:1}img{width:100%}figcaption{padding:8px}td,th{padding:12px;border-bottom:1px solid #4b5c6d}a{color:#9df}p{line-height:1.7}h2{font-size:19px}</style><h1>新真实30张：固定模型小样本验证</h1><p>未微调，未调整阈值；全图输入。20张已有单框，10张旧人工记录为无目标，均可能存在漏标。青色是已有人工框，橙色是模型固定阈值输出。</p><table><tr><th>模型</th><th>匹配已有框</th><th>已标目标检出率@IoU0.5</th><th>有输出图片</th><th>冻结阈值</th></tr>'+table+'</table><p>这里只报告已标注范围的检出率，不是全图完整Recall。未匹配预测不自动计FP，完整Precision和定位F1暂不计算。记录日期仅作来源隔离代理，本批仍是开发验证。</p><p><a href="comparison.csv">结果表</a> · <a href="selection_manifest.json">推理前固定清单</a></p>'+''.join(cards)+'</html>'
    (out/'真实小样本验证.html').write_text(page,encoding='utf-8')
    write(out/'completion_receipt.json',{'utc':utc(),'status':'completed','images':30,'fixed_thresholds':True,'real_optimization':0,
        'arms':receipts,'real_full_precision_f1_computed':False,'selection_sha256':sha(out/'selection_manifest.json'),
        'result_sha256':{p.name:sha(p) for p in [out/'comparison.csv',out/'observed_annotation_summary.json']}})
    print(json.dumps(summaries,ensure_ascii=False),flush=True)

def infer(out):
    import torch,gc
    from models import MobileEncoder,QwenEncoder,LocalizationHead,decode
    from real_inference_preview import heat_overlay,state_digest
    from run_all import single_run_lock
    protocol=read(out/'protocol.json');selection=read(out/'selection_manifest.json');started=time.monotonic()
    assert len(selection['records'])==30 and not (out/'completion_receipt.json').exists()
    assert not list(out.glob('predictions_*.json')) and not list((out/'images').glob('*'))
    assert sha(ROOT/'models.py')==sha(RUN/'training_source/models.py')
    results={};receipts={};code=1
    with single_run_lock():
        try:
            assert torch.cuda.is_available();device=torch.device('cuda:0');free,_=torch.cuda.mem_get_info();assert free>2*1024**3
            config=read(RUN/'resolved_config.json')
            for arm in ['mobilenet','qwen']:
                assert sha(RUN/arm/'best.pt')==protocol['checkpoint_sha256'][arm]
                encoder=MobileEncoder(device,ROOT/'assets') if arm=='mobilenet' else QwenEncoder(config['qwen_model_path'],device)
                saved=read(RUN/arm/'encoder_receipt.json');key='weights_sha256' if arm=='mobilenet' else 'loaded_vision_tensor_sha256'
                assert encoder.receipt[key]==saved[key]
                checkpoint=torch.load(RUN/arm/'best.pt',map_location='cpu',weights_only=False)
                head=LocalizationHead(encoder.channels,config['head_initialization_seed']);head.load_state_dict(checkpoint['head'],strict=True)
                head=head.to(device).eval().requires_grad_(False);before=state_digest(head);threshold=protocol['score_thresholds'][arm]
                assert checkpoint['state']['threshold']==threshold
                rows=[]
                for r in selection['records']:
                    assert time.monotonic()-started<protocol['max_hours']*3600 and shutil.disk_usage(out).free>protocol['min_free_gib']*1024**3
                    p=out/r['input_copy'];assert sha(p)==r['sha256']
                    with Image.open(p) as im:image=im.convert('RGB')
                    with torch.inference_mode():
                        feature=encoder.encode([image],config['image_size']);obj,raw=head(feature.half().float());candidate=decode(obj,raw)[0]
                    present=candidate['score']>=threshold;outputs=[candidate['xyxy']] if present else []
                    matches,matrix=observed_matches(outputs,r['known_boxes'])
                    display=image.copy();d=ImageDraw.Draw(display)
                    for b in r['known_boxes']:d.rectangle(tuple(b),outline='#46e8f0',width=2)
                    for b in outputs:d.rectangle(tuple(b),outline='#ffac40',width=3)
                    prefix=f"images/{r['id']}_{arm}"
                    display.save(out/f'{prefix}_comparison.png');heat_overlay(image,obj.sigmoid()[0,0].float().cpu().numpy()).save(out/f'{prefix}_response.png')
                    np.savez_compressed(out/f'{prefix}_raw.npz',objectness_logits=obj[0,0].float().cpu().numpy(),raw_boxes=raw[0].float().cpu().numpy())
                    item={'id':r['id'],'filename':r['filename'],'preview_index':r['preview_index'],'human_decision':r['human_decision'],
                        'image_sha256':r['sha256'],'known_boxes':r['known_boxes'],'candidate':candidate,'threshold':threshold,
                        'output_present':present,'output_boxes':outputs,'observed_matches':matches,'iou_matrix_for_displayed_output_vs_known_boxes':matrix,
                        'unmatched_output_count':len(outputs)-len(matches),'unmatched_output_semantics':'pending human review, not automatically FP',
                        'comparison_image':f'{prefix}_comparison.png','response_image':f'{prefix}_response.png'}
                    rows.append(item);append(out/'journal.jsonl',{'event':'frozen_forward','arm':arm,'forward_images':len(rows),'new_updates':0,'id':r['id']})
                    print(f'{arm}: {len(rows)}/30, output={present}, matched_known={len(matches)}',flush=True)
                assert before==state_digest(head)
                receipts[arm]={'encoder_forward_images':30,'head_forward_images':30,'new_optimization':0,'threshold':threshold,
                    'checkpoint_sha256':sha(RUN/arm/'best.pt'),'head_state_unchanged_sha256':before,'checkpoint_selected_update':checkpoint['state']['updates'],
                    'encoder_source_verified':True}
                write(out/f'predictions_{arm}.json',rows);write(out/f'receipt_{arm}.json',receipts[arm]);results[arm]=rows
                del encoder,head,checkpoint,feature,obj,raw;gc.collect();torch.cuda.empty_cache()
            finish(out,selection,results,receipts);code=0
        except BaseException as e:
            write(out/'failure.json',{'utc':utc(),'message':str(e),'traceback':traceback.format_exc(),'automatic_replay':False});raise
        finally:write(out/'process_exit.json',{'utc':utc(),'pid':os.getpid(),'exit_code':code})
    write(RUN/'latest_real_small_validation.json',{'output':str(out),'phase':'fixed-model real validation complete','training_added':0})

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','infer']);p.add_argument('--output');args=p.parse_args()
    if args.mode=='prepare':prepare()
    else:infer(Path(args.output) if args.output else Path(read(RUN/'latest_real_small_validation.json')['output']))
if __name__=='__main__':main()
