"""CPU-only collection of six completed experiments; no model load/inference."""
import collections,csv,hashlib,json,os,shutil,sys,time
from pathlib import Path
from datetime import datetime,timezone
from zoneinfo import ZoneInfo
import cv2,numpy as np
from PIL import Image,ImageDraw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent.parent
SKILL=Path('C:/Users/DeepLearningGroup/.codex/skills/math-modeling/tools/figure')
sys.path.insert(0,str(SKILL/'scripts'))
from setup_style import setup_style
from visual_qa import audit_layout,render_preview

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for a in iter(lambda:f.read(4*1024**2),b''):h.update(a)
    return h.hexdigest()
def utc():return datetime.now(timezone.utc).isoformat()

SPECS=[
 {'id':'A','root':'三方法全新训练_20261103','arm':'A_PPCAM_real','title':'A 原版PPCAM｜真实类别',
  'short':'A 原版PPCAM\n真实类别100','kind':'cam','key':'native_PPCAM_class1','S':'保留','train':'真实类别100轮','supervision':'仅真实类别','readout':'原生 P×S；最大连通域'},
 {'id':'A_noS','root':'PPCAM_去S双组对照_20261104','arm':'A_noS_real','title':'A′ 去S PPCAM｜真实类别',
  'short':"A' 去S PPCAM\n真实类别100",'kind':'object20','key':'objectness','S':'移除','train':'真实类别100轮','supervision':'类别＋图像级presence','readout':'objectness；最大连通域'},
 {'id':'C','root':'三方法全新训练_20261103','arm':'C_PPCAM_synthetic_real','title':'C 原版PPCAM｜合成类别→真实',
  'short':'C 原版PPCAM\n合成类别20＋真实100','kind':'cam','key':'native_PPCAM_class1','S':'保留','train':'合成类别20＋真实类别100轮','supervision':'仅合成／真实类别','readout':'原生 P×S；最大连通域'},
 {'id':'C_noS','root':'PPCAM_去S双组对照_20261104','arm':'C_noS_synthetic_real','title':'C′ 去S PPCAM｜合成类别→真实',
  'short':"C' 去S PPCAM\n合成类别20＋真实100",'kind':'object20','key':'objectness','S':'移除','train':'合成类别20＋真实类别100轮','supervision':'类别＋图像级presence','readout':'objectness；最大连通域'},
 {'id':'B','root':'三方法全新训练_20261103','arm':'B_Qwen_PSAM','title':'B Qwen＋PSAM｜合成定位→真实',
  'short':'B Qwen＋PSAM\n合成定位20＋真实100','kind':'object14','key':'objectness','S':'移除','train':'合成定位20＋真实类别100轮','supervision':'合成框／掩膜＋类别；真实类别＋合成回放','readout':'objectness＋框回归；最高分单框'},
 {'id':'Q','root':'Qwen替换ViT_原版PPCAM_20261104','arm':'Qwen_PPCAM','title':'Q Qwen前端＋原PPCAM｜真实类别',
  'short':'Q Qwen前端＋PPCAM\n真实类别100','kind':'cam','key':'R','S':'保留','train':'真实类别100轮','supervision':'仅真实类别','readout':'原生 P×S；最大连通域'}
]

def verify_used(path,run,receipt,bindings):
    path=Path(path);expected=receipt['outputs_sha256'][str(path.relative_to(run))]
    actual=sha(path);assert actual==expected,'Changed source result: '+str(path)
    bindings[str(path)]=actual

def norm(a):
    a=np.asarray(a,np.float32)
    return (a-a.min())/(a.max()-a.min()) if a.max()>a.min() else np.zeros_like(a)

def display_map(a,kind,w,h):
    a=np.asarray(a,np.float32);assert a.ndim==2 and np.isfinite(a).all()
    if kind=='cam':return norm(cv2.resize(a,(w,h),interpolation=cv2.INTER_LINEAR))
    n=a.shape[0];assert a.shape==(n,n) and (a>=0).all() and (a<=1).all()
    yy,xx=np.mgrid[:n,:n];center=(n-1)/2;radius=6.9 if n==14 else 9.8
    valid=((xx-center)**2+(yy-center)**2<radius**2).astype(np.float32)
    # Match each existing renderer's order of mask and interpolation exactly.
    if kind=='object14':return cv2.resize(a*valid,(w,h),interpolation=cv2.INTER_LINEAR)
    return cv2.resize(a,(w,h),interpolation=cv2.INTER_LINEAR)*cv2.resize(valid,(w,h),interpolation=cv2.INTER_NEAREST)

def paint(image,field,predictions,cmap='magma',signed=False):
    a=np.asarray(image.convert('RGB'));h,w=a.shape[:2]
    field=cv2.resize(field,(w,h),interpolation=cv2.INTER_LINEAR)
    if signed:
        peak=float(np.abs(field).max());f=.5+field/(2*peak) if peak else np.full_like(field,.5)
    else:f=field
    color=np.asarray(matplotlib.colormaps[cmap](np.clip(f,0,1))[:,:,:3])*255
    result=Image.fromarray(np.uint8(.55*a+.45*color));d=ImageDraw.Draw(result)
    for b in predictions:d.rectangle(tuple(b['xyxy']),outline=(230,159,0),width=3)
    return result

def figure_for(row,methods,out,number):
    # QA/savefig temporarily restores layout engines; keep the global defaults
    # disabled too so that this manual image grid retains its reserved margins.
    plt.rcParams['figure.constrained_layout.use']=False
    plt.rcParams['figure.autolayout']=False
    fig,ax=plt.subplots(2,7,figsize=(14,5.6),constrained_layout=False);fig.set_layout_engine('none')
    fig.subplots_adjust(left=.025,right=.995,top=.82,bottom=.18,wspace=.03,hspace=.035)
    original=np.asarray(Image.open(out/row['original']).convert('RGB'))
    for i in [0,1]:ax[i,0].imshow(original);ax[i,0].set_axis_off()
    ax[0,0].set_title('原图',fontsize=8)
    for j,m in enumerate(methods,1):
        for i,suffix in [(0,'_box.jpg'),(1,'_heat_magma.jpg')]:
            ax[i,j].imshow(np.asarray(Image.open(out/(row['methods'][m['id']]['base']+suffix))))
            ax[i,j].set_axis_off()
        scale='按图归一化' if m['kind']=='cam' else 'objectness 0–1'
        ax[0,j].set_title(m['short'],fontsize=8,pad=6)
        ax[1,j].text(.5,-.025,scale,ha='center',va='top',fontsize=6.5,transform=ax[1,j].transAxes)
    fig.text(.004,.67,'框',fontsize=9,va='center');fig.text(.003,.29,'热\n图',fontsize=9,va='center')
    fig.suptitle(row['id']+' · '+row['relative'],fontsize=11,y=.97)
    fig.text(.025,.90,'同图六组，固定最终轮次；橙框保留原始坐标，无框输出原样保留。',fontsize=8)
    cax=fig.add_axes([.40,.065,.22,.018]);bar=fig.colorbar(ScalarMappable(norm=Normalize(0,1),cmap='magma'),cax=cax,orientation='horizontal',ticks=[0,.5,1]);bar.ax.tick_params(labelsize=7)
    fig.text(.025,.012,'同色图用于统一阅读；归一化热图与概率图量纲不同，颜色不能作为置信度排名。B使用合成定位监督，其余仅类别监督。',fontsize=7)
    issues=[]
    if number in [0,49,99]:
        issues=audit_layout(fig)
        assert not any(v[0]=='FAIL' for v in issues),str(issues)
    path=out/'figures'/(row['id']+'.png');fig.savefig(path,dpi=300,facecolor='white')
    if number==0:
        render_preview(fig,str(out/'preview.png'),dpi=150)
        fig.savefig(out/'figures'/(row['id']+'.svg'),facecolor='white')
        fig.savefig(out/'figures'/(row['id']+'.pdf'),facecolor='white')
        Image.open(out/'preview.png').convert('L').save(out/'preview_grayscale.png')
    plt.close(fig);return issues

def main():
    stamp=datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S_%f');out=ROOT/('run_'+stamp);out.mkdir(parents=True,exist_ok=False)
    (out/'images').mkdir();(out/'figures').mkdir();bindings={};runs={};info={};all_records={};inputs={};profiles=[]
    for spec in SPECS:
        root=PROJECT/spec['root'];run=Path(read(root/'latest_completed.json')['path'])
        if str(run) not in runs:
            receipt=read(run/'completion_receipt.json');assert receipt['status']=='PASS' and read(run/'supervisor_exit.json')['exit_code']==0
            assert read(run/'integrity_audit.json')['status']=='PASS'
            runs[str(run)]=receipt
            for p in [run/'completion_receipt.json',run/'supervisor_exit.json',run/'integrity_audit.json']:
                bindings[str(p)]=sha(p)
        receipt=runs[str(run)];arm=run/spec['arm']
        for stage in ['train','infer']:
            p=run/(spec['arm']+'_'+stage+'_process_exit.json')
            if spec['id']=='Q':p=run/(stage+'_process_exit.json')
            e=read(p);assert e['exit_code']==0 and e['durable_wait'];bindings[str(p)]=sha(p)
        for name in ['predictions.json','training_receipt.json','inference_receipt.json','history.json']:
            verify_used(arm/name,run,receipt,bindings)
        tr=read(arm/'training_receipt.json');inf=read(arm/'inference_receipt.json');assert tr['status']==inf['status']=='PASS'
        target_file=root/'data/targets.json';target_sha=read(run/'source_binding.json')[str(Path('data')/'targets.json')]
        assert sha(target_file)==target_sha;bindings[str(target_file)]=target_sha
        targets=read(target_file);records={r['id']:r for r in read(arm/'predictions.json')};assert len(targets)==len(records)==100
        if not inputs:inputs={r['id']:r for r in targets};first_run=run
        assert {r['id']:r['image_sha256'] for r in targets}=={k:r['image_sha256'] for k,r in inputs.items()}
        for r in targets:
            rec=records[r['id']];assert rec['image_sha256']==r['image_sha256'] and len(rec['predictions'])<=1
            for b in rec['predictions']:
                x1,y1,x2,y2=b['xyxy'];assert np.isfinite(b['xyxy']).all() and 0<=x1<x2<=r['width'] and 0<=y1<y2<=r['height']
            rawpath=arm/'raw'/(r['id']+'.npz');verify_used(rawpath,run,receipt,bindings)
            with np.load(rawpath,allow_pickle=False) as raw:
                assert spec['key'] in raw.files,(spec['id'],raw.files)
                a=raw[spec['key']];assert a.ndim==2 and np.isfinite(a).all()
                for k in raw.files:assert np.isfinite(raw[k]).all(),str(rawpath)+' '+k
                profiles.append({'method':spec['id'],'id':r['id'],'image_sha256':r['image_sha256'],'map_key':spec['key'],
                    'map_shape':str(a.shape),'map_min':float(a.min()),'map_max':float(a.max()),'predictions':len(rec['predictions'])})
            for suffix in ['_box.jpg','_heat.jpg']:verify_used(arm/'panels'/(r['id']+suffix),run,receipt,bindings)
        h=read(arm/'history.json');real_epochs=sum(x.get('phase','real')=='real' and x.get('epoch',0)>0 for x in h)
        source_epochs=sum(x.get('phase')=='source' for x in h);assert real_epochs==100
        info[spec['id']]={**spec,'run':str(run),'arm_path':str(arm),'counts':tr['counts'],'real_epochs':real_epochs,'source_epochs':source_epochs,
            'empty_outputs':sum(not r['predictions'] for r in records.values()),'predictions':len(records)}
        all_records[spec['id']]=records
        print('AUDITED '+spec['id']+' '+str(len(records))+' images; raw keys '+','.join(np.load(arm/'raw'/(targets[0]['id']+'.npz')).files),flush=True)
    write(out/'source_bindings.json',bindings)
    write(out/'data_profile.json',{'methods':list(info.values()),'cases':100,'method_case_rows':len(profiles),'missing_maps':0,'missing_predictions':0,
        'image_SHA_aligned':True,'source_runs':list(runs),'frames_with_training_name_overlap':sum(r['frame_name_training_overlap'] for r in inputs.values()),
        'new_GPU_forwards':0,'new_optimizer_updates':0,'computed_F1_IoU':False})
    with (out/'source_data.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(profiles[0]));w.writeheader();w.writerows(profiles)
    write(out/'figure_contract.json',{'purpose':'Show every completed method on the exact same100 images for manual comparison; no performance ranking or correctness claim',
        'evidence':'Per case: archived original, source box coordinates, source raw main heatmap; auxiliary maps only where actually exported',
        'layout':'paired image plates, interactive method selection; all100 cases exported as fixed same-layout plates',
        'backend':'Python/Matplotlib and Pillow; no new inference','export':'screen review gallery + 300dpi PNG per case; first case additionally SVG/PDF with editable text',
        'scales':'CAM minmax after resize; objectness absolute0..1 with native camera mask; signed S auxiliary centered diverging palette',
        'image_integrity':'Original/box panels copied verbatim with SHA; only new heat palette rendered from archived raw numeric maps. No coordinate recomputation.',
        'journal':'Screen-review deliverable, no target journal requested; not claimed to be submission-ready'})
    setup_style(journal='general',lang='zh',use_sciplots=False)
    plt.rcParams.update({'svg.fonttype':'none','pdf.fonttype':42,'axes.unicode_minus':False})
    data=[];qa=[];flat=[];start=time.time()
    for number,r in enumerate(inputs.values()):
        original=first_run/'originals'/(r['id']+Path(r['image']).suffix.lower());assert sha(original)==r['image_sha256']
        bindings[str(original)]=sha(original);dst=out/'images'/(r['id']+original.suffix.lower());shutil.copyfile(original,dst)
        with Image.open(dst) as im:image=im.convert('RGB')
        row={**r,'original':str(dst.relative_to(out)).replace('\\','/'),'methods':{},'plate':'figures/'+r['id']+'.png'}
        for spec in SPECS:
            mid=spec['id'];arm=Path(info[mid]['arm_path']);rec=all_records[mid][r['id']];folder=out/'panels'/mid;folder.mkdir(parents=True,exist_ok=True)
            base=folder/r['id']
            for old,new in [('_box.jpg','_box.jpg'),('_heat.jpg','_heat_original.jpg')]:shutil.copyfile(arm/'panels'/(r['id']+old),str(base)+new)
            with np.load(arm/'raw'/(r['id']+'.npz'),allow_pickle=False) as raw:
                field=display_map(raw[spec['key']],spec['kind'],r['width'],r['height'])
                paint(image,field,rec['predictions']).save(str(base)+'_heat_magma.jpg',quality=94)
                aux={}
                for k in ['P','S']:
                    if k not in raw.files:continue
                    a=np.asarray(raw[k],np.float32).squeeze();assert a.ndim==2
                    is_signed=k=='S';probability=mid=='B' and k=='P'
                    auxfield=a if is_signed or probability else norm(a)
                    paint(image,auxfield,[],'RdBu_r' if is_signed else 'magma',signed=is_signed).save(str(base)+'_'+k+'.jpg',quality=94)
                    aux[k]={'path':str(Path(str(base)+'_'+k+'.jpg').relative_to(out)).replace('\\','/'),
                            'scale':'signed S centered on0' if is_signed else 'probability0..1' if probability else 'per-map minmax'}
            row['methods'][mid]={'base':str(base.relative_to(out)).replace('\\','/'),'predictions':rec['predictions'],'aux':aux,
                'scale':'按图归一化' if spec['kind']=='cam' else 'objectness 概率0–1'}
            pred=rec['predictions'][0] if rec['predictions'] else {}
            flat.append({'id':r['id'],'filename':r['relative'],'image_sha256':r['image_sha256'],'method':mid,
                'method_title':spec['title'],'xyxy':json.dumps(pred.get('xyxy')),'empty':not bool(rec['predictions']),
                'frame_name_training_overlap':r['frame_name_training_overlap']})
        issues=figure_for(row,SPECS,out,number);qa.append({'id':r['id'],'layout_issues':issues});data.append(row)
        if (number+1)%10==0:print(f'RENDERED {number+1}/100 cases ({time.time()-start:.1f}s)',flush=True)
    with (out/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    write(out/'methods.json',list(info.values()));write(out/'data.json',data);write(out/'layout_QA.json',qa)
    (out/'data.js').write_text('const DATA='+json.dumps(data,ensure_ascii=False,allow_nan=False)+';\nconst METHODS='+json.dumps(list(info.values()),ensure_ascii=False,allow_nan=False)+';',encoding='utf-8')
    (out/'index.html').write_text((ROOT/'page.html').read_text(encoding='utf-8'),encoding='utf-8')
    write(out/'source_bindings.json',bindings)
    summary=['# 六组定位图总对比','', '同100张原图、600组预测；使用已完成最终轮次结果，无新增推理、训练、F1或IoU。','',
        '|编号|方法|训练|S|框读出|空输出数（不是准确性）|','|---|---|---|---|---|---|']
    for m in info.values():summary.append('|'+ '|'.join([m['id'],m['title'],m['train'],m['S'],m['readout'],str(m['empty_outputs'])])+'|')
    summary+=['','图册支持方法筛选、对照预设、原色/统一配色、P/S辅助图、搜索、分页和逐张PNG下载。',
        '对照边界：原A/C只用类别CE；去S组增加图像级presence并改取框；B使用合成框/掩膜；Q使用冻结官方Qwen前端和保留的原耦合模块。它们不是所有条件相同的单变量消融。',
        '24张为训练同帧名的其他版本；其余未命中也不保证事件独立。标注可能漏标，未计算定位指标或自动判真假。',
        '统一magma色图只改变显示。CAM按图minmax，objectness保留概率0–1；同颜色不代表可跨方法比较的置信度。原始配色图逐字节保留。',
        'P/S只有实际导出过的组提供；不补造缺失分支。原始数据和坐标来源见source_bindings.json、source_data.csv、comparison.csv。']
    (out/'对比说明.md').write_text('\n'.join(summary),encoding='utf-8')
    for row in data:
        assert (out/row['plate']).exists()
        for m in row['methods'].values():
            for suffix in ['_box.jpg','_heat_original.jpg','_heat_magma.jpg']:assert (out/(m['base']+suffix)).exists()
    outputs={str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()}
    write(out/'completion_receipt.json',{'status':'GENERATED_AWAITING_VISUAL_REVIEW','utc':utc(),'cases':len(data),'method_case_pairs':len(flat),
        'methods':list(info),'missing_panels':0,'new_GPU_forwards':0,'new_optimization_updates':0,'computed_F1_IoU':False,
        'script_sha256':sha(__file__),'outputs_sha256':outputs,'semantic_correctness_certified':False})
    write(ROOT/'latest_run.json',{'path':str(out),'gallery':str(out/'index.html'),'utc':utc()})
    print('GENERATED '+str(out),flush=True)

if __name__=='__main__':main()
