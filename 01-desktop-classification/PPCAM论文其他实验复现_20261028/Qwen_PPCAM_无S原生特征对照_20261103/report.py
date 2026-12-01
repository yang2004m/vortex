import argparse,html,csv
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from common import read,write,sha,utc
def report(run):
    run=Path(run);assert read(run/'integrity_audit.json')['status']=='PASS';out=run/'review';out.mkdir(exist_ok=False);rows=[];cards=[]
    for arm in ['direct','residual_psam']:
        p=run/arm;s=read(p/'summary.json')
        for prefix in ['source','selected','final']:
            syn=read(p/f'{prefix}_synthetic_test_metrics.json');real=read(p/f'{prefix}_real_known_metrics.json');cls=read(p/f'{prefix}_real_unboxed_metrics.json')
            rows.append({'arm':arm,'checkpoint':prefix,'parameters':s['parameters'],'source_selected_epoch':s['state']['source_selected_epoch'],'real_selected_epoch':s['state']['real_selected_epoch'],
                'threshold':syn['threshold'],'synthetic_box_f1':syn['localization']['f1'],'real_known_matches':real['known_matches'],'real_known_targets':real['known_targets'],
                'real_known_mean_best_iou':real['known_mean_best_iou'],'real_class_macro_f1':cls['classification']['macro_f1'],'real_positive_recall':cls['classification']['classes'][1]['recall'],'real_localization_f1':None})
        for prefix in ['source','selected']:
            rec=read(p/f'{prefix}_real_known_predictions.json');raw=np.load(p/f'{prefix}_real_known_raw.npz')
            for i,r in enumerate(rec[:12]):
                sheet=Image.new('RGB',(1760,470),(245,245,245));original=Image.open(r['image']).convert('RGB');sheet.paste(original,(0,0));annotated=original.copy();d=ImageDraw.Draw(annotated)
                for b in r['known_boxes']:d.rectangle(b,outline='#56B4E9',width=3)
                for b in r['predictions']:d.rectangle(b['xyxy'],outline='#E69F00',width=3)
                sheet.paste(annotated,(1320,0));dr=ImageDraw.Draw(sheet)
                for col,k in [(1,'P'),(2,'O')]:
                    z=Image.fromarray(np.uint8(np.clip(raw[k][i],0,1)*255)).convert('RGB').resize((440,440),Image.Resampling.BILINEAR);sheet.paste(z,(col*440,0));dr.text((col*440+5,445),k+' fixed scale [0,1]',fill='black')
                dr.text((5,445),arm+' '+prefix+' original',fill='black');dr.text((1325,445),'knownGT=blue detector=orange',fill='black');name=f'{arm}_{prefix}_{i:03}.png';sheet.save(out/name)
                cards.append(f'<figure><figcaption>{arm} {prefix} {html.escape(r["id"])}</figcaption><img loading="lazy" src="{name}"></figure>')
    write(out/'results.json',rows);body=''
    for r in rows:
        vals=[r['arm'],r['checkpoint'],r['parameters'],r['source_selected_epoch'],r['real_selected_epoch'],r['threshold'],f"{r['synthetic_box_f1']:.4f}",f"{r['real_known_matches']}/{r['real_known_targets']}",f"{r['real_class_macro_f1']:.4f}"]
        body+='<tr>'+''.join(f'<td>{v}</td>' for v in vals)+'</tr>'
    epochs=[]
    for arm in ['direct','residual_psam']:
        for e in read(run/arm/'history.json'):
            epochs.append({'arm':arm,'phase':e['phase'],'epoch':e['epoch'],'updates':e['updates'],'synthetic_val_box_f1':e.get('synthetic_validation',{}).get('f1'),
                'real_validation_selection_loss':e.get('real_validation',{}).get('selection_loss')})
    with (out/'epochs.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(epochs[0]));w.writeheader();w.writerows(epochs)
    text='''<!doctype html><meta charset="utf-8"><title>无S原生特征与轻量PSAM对照</title><style>body{font:17px system-ui;margin:25px;background:#f4f7f9;color:#182838}td,th{padding:9px;border:1px solid #789}img{width:100%}figure{margin:26px 0}</style><h1>冻结Qwen：原生特征直接检测 vs 完整旁路＋轻量PSAM</h1><p>两组均无S分支，无P×S门控。主输出来自objectness＋连续框回归；独立图像分类头；P仅为辅助结构监督。原生2560通道特征可直接到达预测头，PSAM修正支路内部秩128、两层，输出投影零初始化。</p><p>两组相同数据和采样、相同检测头、相同合成20轮与真实10轮预算，各2440次正式更新。均为新检测头，未加载旧64通道头。Qwen使用已有特征缓存，0新增编码器前向。源域按合成验证F1与预设阈值选择；真实阶段阈值固定，按图像分类与检测存在性验证损失选择，包含第0轮。</p><p>source/selected/final分别为合成选择、真实适配选择、真实最后一轮。真实框不进入训练、选择或阈值调整；已知框可能漏标，真实定位F1留空。142图为已使用开发诊断集，77图仅做分类；合成父形态3/1/1，不能当独立形态充分扩充或新盲测。</p><p>合成原设计框直接监督最终回归输出，局部掩膜只监督P；未擅自修订原数据。单种子、模型容量不同，不能将差异直接解释为统计显著或某单个模块的唯一因果。结果不自动修改001.md。</p><table><tr><th>模型</th><th>检查点</th><th>参数量</th><th>源选择轮次</th><th>真实选择轮次</th><th>阈值</th><th>合成框F1</th><th>真实已知匹配</th><th>真实77图分类宏F1</th></tr>'''+body+'</table><p>每排：原图、P、objectness、带框原图。固定前12例，未按效果挑选。图册自动生成，待实际人工读图；完整性PASS不代表准确性PASS。</p>'+''.join(cards)
    (out/'index.html').write_text(text,encoding='utf-8');write(out/'receipt.json',{'status':'BUILT_VISUAL_PENDING','utc':utc(),'index_sha256':sha(out/'index.html'),'new_model_forwards':0,'updates':0})
    print('REPORT '+str(out/'index.html'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);report(p.parse_args().run)
