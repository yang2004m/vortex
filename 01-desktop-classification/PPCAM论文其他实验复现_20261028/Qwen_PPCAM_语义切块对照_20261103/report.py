"""CPU report from saved predictions only. No posthoc threshold/weight selection."""
import argparse,html
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from common import read,write,sha,utc

def report(run):
    run=Path(run);assert read(run/'integrity_audit.json')['status']=='PASS';out=run/'review';out.mkdir(exist_ok=False)
    rows=[];cards=[];titles={'baseline':'原权重，未增加训练','crop_only':'只训练切块分类','crop_aligned':'切块分类＋整图对应区域约束'}
    for arm in ['baseline','crop_only','crop_aligned']:
        p=run/arm;crop=read(p/'crop_test.json');src=read(p/'synthetic_test_metrics.json');fixed=read(p/'synthetic_test_fixed05_metrics.json')
        real=read(p/'real_known_metrics.json');rfix=read(p/'real_known_fixed05_metrics.json');summary=read(p/'summary.json')
        rows.append({'arm':arm,'crop_class_macroF1':crop['classification']['macro_f1'],'synthetic_locF1':src['localization']['f1'],
            'synthetic_fixed05_locF1':fixed['localization']['f1'],'threshold':src['threshold'],
            'known_real_matches':real['known_matches'],'known_real_targets':real['known_targets'],'known_real_fixed05_matches':rfix['known_matches'],
            'real_locF1':None,'updates':summary['counts']['optimization_updates']})
        rec=read(p/'real_known_predictions.json');raw=np.load(p/'real_known_raw.npz')
        for i,r in enumerate(rec[:20]):
            base=Image.open(r['image']).convert('RGB').resize((440,440));d=ImageDraw.Draw(base)
            for b in r['known_boxes']:d.rectangle(b,outline='cyan',width=2)
            for b in r['predictions']:d.rectangle(b['xyxy'],outline='orange',width=2)
            sheet=Image.new('RGB',(1760,470),(20,25,30));sheet.paste(base,(0,0));sd=ImageDraw.Draw(sheet)
            for k,key in enumerate(['P','S','R'],1):
                a=np.clip(raw[key][i],0,1);rgb=np.stack([a,.65*np.sqrt(a),1-a],axis=-1)
                sheet.paste(Image.fromarray(np.uint8(rgb*255)).resize((440,440),Image.Resampling.BILINEAR),(k*440,0));sd.text((k*440+10,445),key,fill='white')
            sd.text((10,445),arm+' cyan=knownGT orange=pred',fill='white');name=f'{arm}_{i:03}.png';sheet.save(out/name)
            cards.append(f'<figure><img loading="lazy" src="{name}"><figcaption>{html.escape(titles[arm])}：{html.escape(r["id"])}</figcaption></figure>')
    write(out/'results.json',rows)
    head=['组别','切块分类宏F1','合成定位F1','合成固定0.5 F1','选定阈值','真实已知命中','真实固定0.5命中','新增更新']
    body=''
    for r in rows:
        vals=[titles[r['arm']],f"{r['crop_class_macroF1']:.4f}",f"{r['synthetic_locF1']:.4f}",f"{r['synthetic_fixed05_locF1']:.4f}",r['threshold'],
            f"{r['known_real_matches']}/{r['known_real_targets']}",f"{r['known_real_fixed05_matches']}/{r['known_real_targets']}",r['updates']]
        body+='<tr>'+''.join(f'<td>{v}</td>' for v in vals)+'</tr>'
    text='''<!doctype html><meta charset="utf-8"><title>语义切块对照结果</title><style>body{font:17px system-ui;background:#14202c;color:#eef;margin:24px}td,th{padding:12px;border:1px solid #678}img{width:100%}figure{margin:26px 0}</style><h1>局部切块是否改善语义分支？</h1><p>同一原H权重，Qwen编码器、PSAM和几何头冻结；每组仅1154个语义头参数训练。440×440切块以448×448进入编码器。先按父形态划分，再切块；视图增加不等于独立形态增加。</p><p>切块分类F1与整图定位F1是两种指标。合成框完整时报告定位F1（IoU≥0.5，一对一匹配）；真实框可能漏标，仅显示已有目标命中，不计算真实定位F1。真实数据只作诊断，不用于本次更新或选权重。图册自动生成，尚未进行人工语义验收。</p><table><tr>'''
    text+=''.join(f'<th>{v}</th>' for v in head)+'</tr>'+body+'</table>'+''.join(cards)
    (out/'index.html').write_text(text,encoding='utf-8');write(out/'receipt.json',{'status':'BUILT_VISUAL_REVIEW_PENDING','utc':utc(),'new_forwards':0,'updates':0,'index_sha256':sha(out/'index.html')})
    print('REPORT '+str(out/'index.html'),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);report(p.parse_args().run)
