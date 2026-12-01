"""CPU results atlas from saved raw outputs; visual review remains separate."""
from pathlib import Path
import html
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from common import ROOT,read,write,sha,utc
def run(run):
    run=Path(run);out=run/'review';out.mkdir(exist_ok=False);arms=read(ROOT/'config.json')['arms'];table=[];cards=[]
    for arm in arms:
        p=run/arm;assert read(p/'integrity_audit.json')['status']=='PASS'
        sm=read(p/'selected_synthetic_test_metrics.json');rm=read(p/'selected_real_known_development_metrics.json');cl=read(p/'selected_real_test_unboxed_metrics.json')
        table.append({'arm':arm,'synthetic_f1':sm['localization']['f1'],'synthetic_tp':sm['localization']['tp'],
            'synthetic_fp':sm['localization']['fp'],'synthetic_fn':sm['localization']['fn'],
            'real_class_macro_f1':cl['classification']['macro_f1'],'real_known_recall':rm['known_recall'],
            'real_localization_f1':None,'updates':read(p/'summary.json')['state']['updates']})
        preds=read(p/'selected_real_known_development_predictions.json');raw=np.load(p/'selected_real_known_development_raw.npz')
        for i,r in enumerate(preds[:16]):
            original=Image.open(r['image']).convert('RGB');d=ImageDraw.Draw(original)
            for b in r['ground_truth']:d.rectangle(b,outline='cyan',width=2)
            for b in r['predictions']:d.rectangle(b['xyxy'],outline='orange',width=2)
            sheet=Image.new('RGB',(440*4,470),(20,25,30));sheet.paste(original,(0,0));sd=ImageDraw.Draw(sheet)
            for k,key in enumerate(['P','S','R'],1):
                a=np.clip(raw[key][i],0,1);heat=np.stack([a,np.sqrt(a)*.65,1-a],-1)
                im=Image.fromarray(np.uint8(heat*255)).resize((440,440),Image.Resampling.BILINEAR);sheet.paste(im,(440*k,0));sd.text((440*k+10,445),key,fill='white')
            sd.text((10,445),arm+' original; cyan knownGT / orange prediction',fill='white')
            path=out/f'{arm}_{i:03}.png';sheet.save(path)
            cards.append(f'<figure><img loading="lazy" src="{path.name}"><figcaption>{arm} {html.escape(r["id"])}</figcaption></figure>')
    write(out/'results.json',table)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors=['#0072B2','#D55E00','#009E73','#CC79A7'];styles=['-','--','-.',':']
    for gray in [False,True]:
        fig,axes=plt.subplots(3,1,figsize=(9,10),constrained_layout=True)
        for arm,col,style in zip(arms,colors,styles):
            history=read(run/arm/'history.json');source=[r for r in history if r['phase']=='source'];adapt=[r for r in history if r['phase']=='real']
            for ax,rs,key in [(axes[0],source,'source'),(axes[1],adapt,'replay'),(axes[2],adapt,'real_ce')]:
                if key=='source':y=[next(m['f1'] for m in r['all_thresholds'] if m['threshold']==.5) for r in rs]
                elif key=='replay':y=[next(m['f1'] for m in r['all_thresholds'] if m['threshold']==.5) for r in rs]
                else:y=[r['real_validation_image_ce'] for r in rs]
                ax.plot([r['epoch'] for r in rs],y,label=arm,color='black' if gray else col,linestyle=style)
        for ax,title in zip(axes,['Source validation localization F1, fixed map threshold0.5','Source validation F1 during real adaptation, fixed0.5','Real image-level validation BCE']):
            ax.set_title(title);ax.set_xlabel('Full training-pool pass');ax.grid(alpha=.2);ax.legend()
        axes[0].set_ylim(0,1);axes[1].set_ylim(0,1)
        fig.savefig(out/('curves_gray.png' if gray else 'curves_color.png'),dpi=300)
        if not gray:fig.savefig(out/'curves.svg')
        plt.close(fig)
    rows=''.join('<tr>'+''.join(f'<td>{r[k]}</td>' for k in ['arm','synthetic_f1','real_class_macro_f1','real_known_recall','real_localization_f1','updates'])+'</tr>' for r in table)
    page='<!doctype html><meta charset="utf-8"><title>Qwen PPCAM实验结果</title><style>body{background:#121b25;color:#eef;font:17px system-ui;margin:25px}td,th{padding:12px;border:1px solid #678}img{width:100%}figure{margin:25px 0}</style><h1>旧合成图复用：四组Qwen-PPCAM对照</h1><p>合成F1仅5个设计父图的原划分；真实定位框可能漏标，只报已知目标召回，真实定位F1为空。蓝框为已有人工框，橙框为预测。自动图册不代表人工语义验收。</p><table><tr><th>组</th><th>合成F1</th><th>真实分类macroF1</th><th>真实已知目标召回</th><th>真实定位F1</th><th>有效更新</th></tr>'+rows+'</table><img src="curves_color.png"><details><summary>Gray curves</summary><img src="curves_gray.png"></details>'+''.join(cards)
    (out/'实验结果与热图.html').write_text(page,encoding='utf-8')
    write(out/'receipt.json',{'status':'CPU_DELIVERY_BUILT_VISUAL_PENDING','utc':utc(),'rows':table,
        'panels':len(cards)*4,'new_model_forwards':0,'new_optimization':0,'html_sha256':sha(out/'实验结果与热图.html')})
    print('DELIVERY BUILT '+str(out),flush=True)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args();run(a.run)
