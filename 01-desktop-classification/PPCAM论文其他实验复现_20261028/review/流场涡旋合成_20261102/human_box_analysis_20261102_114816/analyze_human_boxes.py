"""Read-only analysis of the user's latest reviewed boxes, no model execution."""
from pathlib import Path
from datetime import datetime
import json,hashlib,collections,shutil
import numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parent
SCOPE=ROOT.parent/'automatic_annotation_321_20261101/scope_220'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def main():
    out=ROOT/datetime.now().strftime('human_box_analysis_%Y%m%d_%H%M%S');out.mkdir(exist_ok=False)
    (out/'crops').mkdir();(out/'source_reviews').mkdir()
    manifest=json.loads((SCOPE/'data/manifest.json').read_text(encoding='utf-8'))
    rows=[];counts=collections.Counter();negative=[]
    for rec in manifest['records']:
        fs=sorted((SCOPE/'human_reviews'/rec['id']).glob('revision_*.json'))
        if not fs:counts['unreviewed']+=1;continue
        rp=fs[-1];r=json.loads(rp.read_text(encoding='utf-8'));counts[r['status']+':'+r['decision']]+=1
        if r['status']!='approved_complete':continue
        assert r['source_sha256']==rec['sha256']
        if r['decision']=='no_target':negative.append(rec);continue
        p=Path(rec['image_path']);assert sha(p)==rec['sha256']
        with Image.open(p) as im:a=np.array(im.convert('L'))
        for j,b in enumerate(r['boxes']):
            if b['certainty']!='clear':continue
            x1,y1,x2,y2=b['xyxy'];crop=a[int(y1):int(np.ceil(y2)),int(x1):int(np.ceil(x2))]
            rows.append({'image_id':rec['id'],'index':rec['index'],'filename':rec['filename'],'image_path':str(p),
                'source_sha256':rec['sha256'],'review_path':str(rp),'review_sha256':sha(rp),'box_index':j,
                'xyxy':b['xyxy'],'width':x2-x1,'height':y2-y1,'area_fraction':(x2-x1)*(y2-y1)/a.size,
                'aspect_ratio':(x2-x1)/(y2-y1),'crop_p10_p50_p90_p99':np.percentile(crop,[10,50,90,99]).tolist(),
                'note':b.get('note',''),'origin':'latest saved human-approved review, not assistant proposal'})
    stats={'scope_images':len(manifest['records']),'status_counts':dict(counts),'clear_boxes':len(rows),
        'positive_images_with_clear_boxes':len({r['image_id'] for r in rows}),
        'percentiles':{k:np.percentile([r[k] for r in rows],[10,25,50,75,90]).tolist() for k in ['width','height','area_fraction','aspect_ratio']},
        'statistics_scope':'latest human-approved clear boxes only; does not establish no missing objects'}
    # Include the first human-reviewed cases, then sample across local brightness and box size.
    selected=[];seen=set()
    order=sorted(rows,key=lambda r:(r['index'],r['box_index']))
    candidates=order[:8]
    for key in ['area_fraction','aspect_ratio']:
        ordered=sorted(rows,key=lambda r:r[key]);candidates.extend(ordered[i] for i in np.linspace(0,len(ordered)-1,8).round().astype(int))
    ordered=sorted(rows,key=lambda r:r['crop_p10_p50_p90_p99'][2]);candidates.extend(ordered[i] for i in np.linspace(0,len(ordered)-1,12).round().astype(int))
    for r in candidates:
        token=(r['image_id'],r['box_index'])
        if token in seen:continue
        seen.add(token);selected.append(r)
    selected=selected[:32]
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',14)
    for start in range(0,len(selected),8):
        group=selected[start:start+8];sheet=Image.new('RGB',(1280,2*358+40),(23,25,30));d=ImageDraw.Draw(sheet)
        d.text((10,8),'用户最新人工框：左为原图位置，右为框内局部放大（仅显示缩放）',font=font,fill='white')
        for j,r in enumerate(group):
            x=(j%4)*320;y=40+(j//4)*358
            with Image.open(r['image_path']) as im:
                im=im.convert('RGB');thumb=im.resize((160,160));td=ImageDraw.Draw(thumb)
                td.rectangle(tuple(v*160/440 for v in r['xyxy']),outline='#ff5858',width=1)
                crop=im.crop(tuple(r['xyxy']));crop.thumbnail((304,168))
                sheet.paste(thumb,(x+80,y));sheet.paste(crop,(x+(320-crop.width)//2,y+169))
                Image.open(r['image_path']).crop(tuple(r['xyxy'])).save(out/'crops'/f"{start+j+1:02d}_{r['image_id']}_{r['box_index']}.png")
            d.text((x+5,y+338),f"{start+j+1:02d} 原序{r['index']} 框{r['width']:.0f}×{r['height']:.0f}",font=font,fill='white')
            shutil.copy2(r['review_path'],out/'source_reviews'/f"{r['image_id']}.json")
        sheet.save(out/f'annotated_context_crops_{start//8+1:02d}.png')
    write(out/'statistics.json',stats);write(out/'all_clear_boxes.json',rows);write(out/'view_selection.json',selected)
    write(ROOT/'latest_human_analysis.json',{'output':str(out),'statistics':stats})
    shutil.copy2(__file__,out/Path(__file__).name)
    print(json.dumps({'output':str(out),'selected_for_actual_view':len(selected),'statistics':stats},ensure_ascii=False))
if __name__=='__main__':main()
