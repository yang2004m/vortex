"""Select a fixed human-reviewed development preview before model inference; no boxes as input."""
from pathlib import Path
from datetime import datetime
from collections import Counter
import argparse
import json
import shutil
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from common import ROOT, read, write, sha, utc

REVIEW=ROOT.parent/'review/automatic_annotation_321_20261101/scope_220'
REFERENCES=ROOT.parent/'review/几何曲线合成_20261101/pilot_v2_seed26/reference_receipt.json'

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--run')
    args=ap.parse_args()
    run=Path(args.run) if args.run else Path(read(ROOT/'latest_run.json')['run'])
    assert (run/'completion_receipt.json').exists()
    out=ROOT/'real_previews'/datetime.now().strftime('%Y%m%d_%H%M%S')
    out.mkdir(parents=True,exist_ok=False)
    for sub in ['inputs','source','images','source_reviews','logs']:
        (out/sub).mkdir()
    # Exclude the known v2 design-reference IDs; remaining images are still development-exposed.
    excluded={'I1e46d724d28c76aa3034','Icefe37274e70e08382c3','I4d0108cedaf2554bdb9c',
        'I110129396ff7146d44c8','I4b6a09cd6010c562bc9b','I424dd19594fc9fa2b3bb',
        'I43feb11c52dec2feb7be','I841b12858dfd891f15a3'}
    manifest=read(REVIEW/'data/manifest.json')
    pool=[]
    statuses=Counter()
    decisions=Counter()
    for rec in manifest['records']:
        files=sorted((REVIEW/'human_reviews'/rec['id']).glob('revision_*.json'))
        if not files: continue
        rev=read(files[-1])
        statuses[rev.get('status')]+=1
        decisions[rev.get('decision')]+=1
        if rev.get('status')!='approved_complete' or rev.get('decision') not in ['target_present','no_target']:
            continue
        if rec['id'] in excluded: continue
        if rev['source_sha256']!=rec['sha256']: raise RuntimeError('review/source SHA mismatch')
        path=Path(rec['image_path'])
        assert sha(path)==rec['sha256']
        with Image.open(path) as im:
            a=np.asarray(im.convert('L'))
        yy,xx=np.mgrid[:a.shape[0],:a.shape[1]]
        fov=np.hypot(xx-(a.shape[1]-1)/2,yy-(a.shape[0]-1)/2)<.48*min(a.shape)
        # Whole-frame statistics only, no human box positions or old model scores used for selection.
        p90=float(np.percentile(a[fov],90))
        entry={**rec,'review_path':str(files[-1]),'review_sha256':sha(files[-1]),
            'human_decision':rev['decision'],'human_review_status':rev['status'],
            'whole_image_p90':p90,'whole_image_mean':float(a[fov].mean()),
            'selection_date':rec.get('dates',[rec['filename'][1:9]])[0]}
        pool.append(entry)
    chosen=[]
    date_counts=Counter()
    for decision,number in [('target_present',14),('no_target',6)]:
        candidates=sorted([r for r in pool if r['human_decision']==decision],key=lambda r:(r['whole_image_p90'],r['id']))
        desired=np.linspace(0,len(candidates)-1,number).round().astype(int)
        used=set()
        for index in desired:
            ranks=sorted(range(len(candidates)),key=lambda i:(abs(i-index),i))
            for rank in ranks:
                r=candidates[rank]
                if r['id'] not in used and date_counts[r['selection_date']]<2:
                    break
            else:
                raise RuntimeError('insufficient date-diverse approved images for fixed sample')
            used.add(r['id']); date_counts[r['selection_date']]+=1
            chosen.append(r)
    assert len(chosen)==len({r['id'] for r in chosen})==20
    for i,r in enumerate(chosen,1):
        r['preview_index']=i
        shutil.copy2(r['image_path'],out/'inputs'/f"{r['id']}.jpg")
        shutil.copy2(r['review_path'],out/'source_reviews'/f"{r['id']}.json")
        r['input_copy']=f"inputs/{r['id']}.jpg"
        r['copied_source_sha256']=sha(out/r['input_copy'])
        assert r['copied_source_sha256']==r['sha256']
        r['exposure_role']='development preview, not a sealed independent test'
    write(out/'selection_manifest.json',{'created_utc':utc(),'model_run':str(run),'records':chosen,
        'selection_policy':'14 human-positive + 6 human-negative; evenly spread by whole-frame p90; max2 per recorded date; exclude8 known design references; fixed before inference',
        'human_status_counts':dict(statuses),'human_decision_counts':dict(decisions),
        'source_manifest_sha256':sha(REVIEW/'data/manifest.json'),'excluded_design_reference_ids':sorted(excluded),
        'uses_human_boxes_for_model_input':False,'real_localization_f1_planned':False,
        'semantic_subtype_note':'S/spiral subtype is not supplied by the review status; do not assert coverage without visual confirmation',
        'pretrained_base_may_have_unknown_pretraining_exposure':True})
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',13)
    sheet=Image.new('RGB',(1100,40+4*250),(22,25,31))
    d=ImageDraw.Draw(sheet)
    d.text((12,8),'固定20张真实预览：原图，无框；前14张既有选择有目标，后6张无目标',font=font,fill='white')
    for i,r in enumerate(chosen):
        im=Image.open(out/r['input_copy']).convert('RGB').resize((220,220))
        x=(i%5)*220; y=40+(i//5)*250
        sheet.paste(im,(x,y))
        d.text((x+4,y+222),f"{i+1:02d} {r['filename']}",font=font,fill='white')
    sheet.save(out/'原图20张_推理前固定.png')
    shutil.copy2(__file__,out/'source'/Path(__file__).name)
    write(ROOT/'latest_real_preview.json',{'preview':str(out),'selection_utc':utc(),'model_run':str(run)})
    print(json.dumps({'preview':str(out),'human_status_counts':dict(statuses),'selected':20,
        'human_positive':14,'human_negative':6,'recorded_dates':len(date_counts)},ensure_ascii=False))

if __name__=='__main__': main()
