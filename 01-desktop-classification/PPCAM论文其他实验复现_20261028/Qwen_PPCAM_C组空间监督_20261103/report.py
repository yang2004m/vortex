"""C report from saved outputs; old crop results are reference, not a new equal-selection ablation."""
import argparse,html
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from common import CROP_RUN,read,write,sha,utc

def report(run,include_previous=True):
    run=Path(run);assert read(run/'integrity_audit.json')['status']=='PASS';out=run/'review';out.mkdir(exist_ok=False);table=[];cards=[]
    for arm in ['baseline','C_mask']:
        p=run/arm;sm=read(p/'synthetic_test_metrics.json');rm=read(p/'real_known_metrics.json');ss=read(p/'summary.json')
        table.append({'arm':arm,'synthetic_localization_f1_fixed05':sm['localization']['f1'],'synthetic_tp':sm['localization']['tp'],
            'synthetic_fp':sm['localization']['fp'],'synthetic_fn':sm['localization']['fn'],'real_known_matches':rm['known_matches'],
            'real_known_targets':rm['known_targets'],'real_localization_f1':None,'selected_epoch':ss['state']['selected_epoch'],
            'new_updates':ss['counts']['optimization_updates'],'selection':'synthetic full-image val F1@0.5, spatial BCE tie-break'})
        rows=read(p/'real_known_predictions.json');raw=np.load(p/'real_known_raw.npz')
        # Fixed first12 entries; no selection for favorable outcome.
        for i,r in enumerate(rows[:12]):
            sheet=Image.new('RGB',(1760,470),(245,245,245));base=Image.open(r['image']).convert('RGB').resize((440,440));d=ImageDraw.Draw(base)
            for b in r['known_boxes']:d.rectangle(b,outline='#56B4E9',width=3)
            for b in r['predictions']:d.rectangle(b['xyxy'],outline='#E69F00',width=3)
            sheet.paste(base,(0,0));sd=ImageDraw.Draw(sheet)
            for col,k in enumerate(['P','S','R'],1):
                a=np.uint8(np.clip(raw[k][i],0,1)*255);im=Image.fromarray(a).convert('RGB').resize((440,440),Image.Resampling.BILINEAR);sheet.paste(im,(440*col,0));sd.text((440*col+10,445),k+' absolute scale[0,1]',fill='black')
            sd.text((10,445),arm+' knownGT=blue pred05=orange',fill='black');name=f'{arm}_{i:03}.png';sheet.save(out/name)
            cards.append(f'<figure><figcaption>{arm} {html.escape(r["id"])}</figcaption><img loading="lazy" src="{name}"></figure>')
    if include_previous:
        for arm in ['crop_only','crop_aligned']:
            p=CROP_RUN/arm;sm=read(p/'synthetic_test_fixed05_metrics.json');rm=read(p/'real_known_fixed05_metrics.json');ss=read(p/'summary.json')
            table.append({'arm':'previous_'+arm,'synthetic_localization_f1_fixed05':sm['localization']['f1'],'synthetic_tp':sm['localization']['tp'],
                'synthetic_fp':sm['localization']['fp'],'synthetic_fn':sm['localization']['fn'],'real_known_matches':rm['known_matches'],
                'real_known_targets':rm['known_targets'],'real_localization_f1':None,'selected_epoch':ss['state']['selected_epoch'],
                'new_updates':ss['counts']['optimization_updates'],'selection':'previous crop validation macro-F1; not same checkpoint-selection policy as C'})
    write(out/'results.json',table)
    with (out/'epochs.csv').open('w',encoding='utf-8') as f:
        f.write('epoch,updates,train_spatial_bce,val_spatial_bce,val_box_f1_fixed05,learning_rate\n')
        for h in read(run/'C_mask/history.json'):f.write(','.join(str(v) for v in [h['epoch'],h['updates'],h['training_spatial_bce'],h['validation_spatial']['balanced_bce'],h['validation_loc_fixed05']['f1'],h['learning_rate']])+'\n')
    body=''
    for r in table:
        vals=[r['arm'],f"{r['synthetic_localization_f1_fixed05']:.4f}",r['synthetic_tp'],r['synthetic_fp'],r['synthetic_fn'],
            f"{r['real_known_matches']}/{r['real_known_targets']}",r['selected_epoch'],r['new_updates']]
        body+='<tr>'+''.join(f'<td>{v}</td>' for v in vals)+'</tr>'
    text='''<!doctype html><meta charset="utf-8"><title>C组语义空间监督</title><style>body{font:17px system-ui;margin:26px;background:#f5f7f9;color:#182838}td,th{padding:10px;border:1px solid #789}img{width:100%}figure{margin:25px 0}</style><h1>C组：合成掩膜监督语义空间图</h1><p>Qwen、P/PSAM、几何头冻结，只更新1154个语义参数。目标核心正类，远离目标区域负类，边界和视场外忽略。主阈值固定0.5，按合成整图定位验证F1选权重；同分按空间BCE，再按较早轮次。真实图不参与训练或选择。</p><p>与旧切块组同为2880次优化；整图1536张对应30轮，旧切块2304张对应20轮，视图和权重选择规则不同。旧组仅作参考，不能把差异全部归因于空间损失。训练3、验证1、测试1个设计父形态的局限不变，当前集合是开发对照，不能替代新独立盲测。</p><p>合成定位F1使用IoU≥0.5一对一匹配。真实框可能漏标，仅列已有目标命中，真实定位F1留空。网格语义F1与框定位F1在原始指标文件中分列，不能混用。图册自动生成，待实际人工检查；完整性PASS不等于效果PASS。</p><table><tr><th>方法</th><th>合成定位F1@0.5</th><th>TP</th><th>FP</th><th>FN</th><th>真实已知命中</th><th>选中轮次</th><th>训练更新</th></tr>'''+body+'</table>'+''.join(cards)
    (out/'index.html').write_text(text,encoding='utf-8');write(out/'receipt.json',{'status':'BUILT_VISUAL_PENDING','utc':utc(),'new_forwards':0,'updates':0,'index_sha256':sha(out/'index.html')});print('C REPORT '+str(out/'index.html'),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);report(p.parse_args().run)
