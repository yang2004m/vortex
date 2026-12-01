"""Read-only report expansion from locked OOF caches; no torch/model loading."""
from pathlib import Path
from datetime import datetime, timezone
import base64, csv, hashlib, html, io, json, math, os, re, shutil, subprocess, sys
import numpy as np
os.environ['MPLCONFIGDIR']=str(Path(__file__).resolve().parent/'.mplconfig')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
from scipy.optimize import linear_sum_assignment
import markdown

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
HIST=ROOT.parent/'完整形态配对学习_20261020'/'review/version_miss_digest_20261020'
FIG=OUT/'figures';TAB=OUT/'tables';ASSETS=OUT/'assets'
for d in (FIG,TAB,ASSETS):d.mkdir(exist_ok=True)
ARMS=['B00_raw_replay448_reused','B01_semantic448','B10_lcn448','B11_lcn_semantic448']
SHORT=['B00 原对照','B01 语义','B10 LCN','B11 联合']
LABELS=dict(zip(ARMS,SHORT))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ent(p):return dict(path=str(Path(p).resolve()),sha256=sha(p),bytes=Path(p).stat().st_size)
def read(p):return json.loads(Path(p).read_text('utf-8'))
def save(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2),'utf-8')
def csvread(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def csvwrite(name,rs):
    with (TAB/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader()
        for r in rs:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()})
def table(headers,rows):return '\n'.join(['|'+'|'.join(headers)+'|','|'+'|'.join(['---']*len(headers))+'|']+['|'+'|'.join(str(x).replace('|','/') for x in row)+'|' for row in rows])
def pct(x):return f'{100*float(x):.2f}%'
def pb(p):return [p[k] for k in ('x1','y1','x2','y2')]
def iou(a,b):
    a=np.array(a,float).reshape(-1,4);b=np.array(b,float).reshape(-1,4)
    wh=np.maximum(np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2]),0)
    inter=wh.prod(-1);aa=np.maximum(a[:,2:]-a[:,:2],0).prod(-1);bb=np.maximum(b[:,2:]-b[:,:2],0).prod(-1)
    return inter/np.maximum(aa[:,None]+bb[None,:]-inter,1e-12)
def match(r,threshold):
    o=iou([pb(p) for p in r['predictions_native']],r['ground_truth_boxes_native']);n,m=o.shape;pairs=[]
    if n and m:
        reward=np.zeros((n+m,n+m));reward[:n,:m]=np.where(o>threshold,min(n,m)+1+o,-1)
        ii,jj=linear_sum_assignment(reward,maximize=True)
        pairs=[(int(i),int(j)) for i,j in zip(ii,jj) if i<n and j<m and o[i,j]>threshold]
    return (len(pairs),n-len(pairs),m-len(pairs)),pairs,o

accept=read(ROOT/'review/local_screen_acceptance.json')
assert sha(accept['reproduction_manifest']['path'])==accept['reproduction_manifest']['sha256']
inventory=read(accept['reproduction_manifest']['path'])
inv={str(Path(e['path']).resolve()):e for e in inventory['files']}
inputs=[ROOT/'protocol.json',ROOT/'data/legacy39.json',ROOT/'results/binding.json',ROOT/'results/screen/oof_records.json',ROOT/'results/screen/seed_metrics.csv',ROOT/'results/screen/iou_metrics.csv',ROOT/'results/screen/fold_metrics.csv',ROOT/'results/screen/synthetic_diagnostic.json',ROOT/'review/screen_numeric_audit.json',ROOT/'review/screen_decision.json',ROOT/'review/local_screen_acceptance.json',ROOT/'review/screen_missed_GT.csv',ROOT/'review/screen_scored_FP.csv',ROOT/'review/screen_paired_miss_changes.csv',ROOT/'review/screen_procedural_pooled_metrics.csv',ROOT/'review/screen_GT_transitions.csv',ROOT/'review/N20080120G055940_literature_assessment_20261020.md',ROOT/'review/next_shape_semantics_plan_DRAFT_20261020.md',ROOT/'review/shape_definition_observation_20261020.md',HIST/'version_summary.csv',HIST/'version_seed_metrics.csv',HIST/'gt_miss_frequency.csv',HIST/'delivery_manifest.json',HIST/'source_binding.json']
input_records=[]
for p in inputs:
    e=ent(p);bound=inv.get(str(p.resolve()));e['verified_against_current_experiment_inventory']=bound is not None
    if bound:assert e['sha256']==bound['sha256']
    input_records.append(e)
assert sha(ROOT/'results/binding.json')=='e33a8cd959b3d824cabfe8891b3d96f6aaa23d47093a15535069499f0f733e4c'
records=read(ROOT/'results/screen/oof_records.json')['records'];assert len(records)==156
assert sha(ROOT/'results/screen/oof_records.json')=='ab181c816a22a002dcf2a0f35c1ae1ce770313120c756098278cab68542e4fb3'
by={}; metrics={};missrows=[]
for r in records:
    assert r['seed']==26 and r['input_size']==448 and r['arm'] in ARMS
    counts,pairs,o=match(r,.5);assert counts==(r['tp'],r['fp'],r['fn'])
    assert set(pairs)=={(x['prediction_index'],x['gt_index']) for x in r['matches']}
    assert all(p['score']>=.3 and all(math.isfinite(float(x)) for x in p.values()) for p in r['predictions_native'])
    raw=r['top10_candidates_before_threshold_and_nms_native'];ro=iou([pb(p) for p in raw],r['ground_truth_boxes_native'])
    rr={k:r[k] for k in ['tp','fp','fn','predictions_native','matches','fn_gt_indices','fp_prediction_indices','final_sha256']}
    rr['max_iou']=[float(x.max()) if len(x) else 0 for x in o];rr['miss_notes']=[];rr['compatible_raw']=[]
    for gi in r['fn_gt_indices']:
        ix=[j for j in range(len(raw)) if ro[j,gi]>.5];best=max(ix,key=lambda j:raw[j]['score']) if ix else None
        n=dict(gt_index=gi,max_raw_iou=float(ro[:,gi].max()) if len(raw) else 0,compatible_raw_score=raw[best]['score'] if best is not None else None)
        rr['miss_notes'].append(n)
        if best is not None:rr['compatible_raw'].append(dict(raw_index=best,gt_index=gi,**raw[best]))
        missrows.append(dict(arm=r['arm'],filename=Path(r['image_path']).name,id=r['id'],fold=r['fold'],G=gi+1,raw_max_iou=n['max_raw_iou'],best_compatible_raw_score=n['compatible_raw_score'],reason='compatible_score_below_threshold' if best is not None else 'no_compatible_raw_top10'))
    rr['compatible_raw']=list({p['raw_index']:p for p in rr['compatible_raw']}.values())
    by.setdefault(r['id'],{})[r['arm']]=rr

items=[];image_sources=[]
for ident,arms in sorted(by.items(),key=lambda t:Path(next(r['image_path'] for r in records if r['id']==t[0])).name):
    assert set(arms)==set(ARMS)
    ref=next(r for r in records if r['id']==ident);p=Path(ref['image_path']);assert sha(p)==ref['image_sha256']
    with Image.open(p) as im:assert im.size==(ref['width'],ref['height'])
    image_sources.append(ent(p))
    items.append(dict(id=ident,filename=p.name,date=ref['group_id'],fold=ref['fold'],width=ref['width'],height=ref['height'],gt=ref['ground_truth_boxes_native'],arms=arms,image_sha256=ref['image_sha256'],image='data:image/jpeg;base64,'+base64.b64encode(p.read_bytes()).decode()))
assert len(items)==39 and sum(len(it['gt']) for it in items)==45 and len({it['date'] for it in items})==28
for a in ARMS:
    rs=[r for r in records if r['arm']==a];tp,fp,fn=[sum(r[k] for r in rs) for k in ('tp','fp','fn')]
    metrics[a]=dict(arm=a,label=LABELS[a],seed=26,tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp),recall=tp/(tp+fn),f1=2*tp/(2*tp+fp+fn),error_images=sum(bool(r['fp'] or r['fn']) for r in rs),fn_images=sum(bool(r['fn']) for r in rs),fp_images=sum(bool(r['fp']) for r in rs),both_images=sum(bool(r['fp'] and r['fn']) for r in rs))
    expected=next(x for x in accept['real_seed_metrics'] if x['arm']==a)
    assert all(metrics[a][k]==expected[k] for k in ['tp','fp','fn','f1'])
assert [metrics[a]['error_images'] for a in ARMS]==[17,18,24,20]
assert sum(any(r['fp'] or r['fn'] for r in it['arms'].values()) for it in items)==29

history=csvread(HIST/'version_summary.csv');seeds=csvread(HIST/'version_seed_metrics.csv')
for s in seeds:
    tp,fp,fn=[int(s[k]) for k in ['tp','fp','fn']];assert abs(2*tp/(2*tp+fp+fn)-float(s['f1']))<1e-14
for h in history:
    x=[s for s in seeds if s['version']==h['version']];assert len(x)==3
    assert abs(np.mean([float(s['f1']) for s in x])-float(h['mean_f1']))<1e-14
    assert abs(np.std([float(s['f1']) for s in x],ddof=1)-float(h['sample_sd_f1']))<1e-14
iou_source=csvread(ROOT/'results/screen/iou_metrics.csv');thresholds=sorted({float(r['strict_iou']) for r in iou_source});ious=[]
for a in ARMS:
    rs=[r for r in records if r['arm']==a]
    for t in thresholds:
        c=np.array([match(r,t)[0] for r in rs]).sum(0);tp,fp,fn=map(int,c);f1=2*tp/(2*tp+fp+fn)
        ref=next(r for r in iou_source if r['arm']==a and float(r['strict_iou'])==t)
        assert all(int(ref[k])==v for k,v in zip(['tp','fp','fn'],c)) and abs(float(ref['f1'])-f1)<1e-14
        ious.append(dict(arm=a,strict_iou=t,score_threshold=.3,tp=tp,fp=fp,fn=fn,f1=f1))
procedural=csvread(ROOT/'review/screen_procedural_pooled_metrics.csv')
changes=csvread(ROOT/'review/screen_paired_miss_changes.csv')
folds=[]
for a in ARMS:
    for f in range(3):
        rs=[r for r in records if r['arm']==a and r['fold']==f];tp,fp,fn=[sum(r[k] for r in rs) for k in ['tp','fp','fn']]
        folds.append(dict(arm=a,seed=26,fold=f,images=len(rs),gt_count=tp+fn,tp=tp,fp=fp,fn=fn,f1=2*tp/(2*tp+fp+fn)))
diag_path=ROOT/'results/screen/synthetic_diagnostic/B00_raw_replay448_reused_fold0_seed26.json'
assert sha(diag_path)==inv[str(diag_path.resolve())]['sha256']
input_records.append(ent(diag_path))
diag=read(diag_path)['payload']['records'];positive=[r for r in diag if r['positive'] and r['view']=='dim'];assert len(positive)==32
real_wh=np.array([[(b[2]-b[0])/it['width'],(b[3]-b[1])/it['height']] for it in items for b in it['gt']])
program_wh=np.array([[(r['boxes'][0][2]-r['boxes'][0][0])/224,(r['boxes'][0][3]-r['boxes'][0][1])/224] for r in positive])
scale_rows=[]
for label,wh,n,size in [('real39_provided45',real_wh,45,448),('procedural_diagnostic_unique32',program_wh,32,224)]:
    scale_rows.append(dict(population=label,boxes=n,input_size=size,median_relative_width=float(np.median(wh[:,0])),median_relative_height=float(np.median(wh[:,1])),median_relative_area=float(np.median(wh.prod(1))),median_input_width_px=float(np.median(wh[:,0])*size),median_input_height_px=float(np.median(wh[:,1])*size)))
assert abs(scale_rows[0]['median_relative_area']-.01037451765)<1e-9
assert abs(scale_rows[1]['median_relative_area']-.1414819834)<1e-9
baseline=[it for it in items if it['arms'][ARMS[0]]['fp'] or it['arms'][ARMS[0]]['fn']]
assert len(baseline)==17
links={it['id']:f'comparison.html?image={it["id"]}' for it in items}
case_link=lambda it:f'[{it["filename"]}]({links[it["id"]]})'
flat=[];checklist=[];predrows=[]
for it in items:
    for a in ARMS:
        r=it['arms'][a]
        flat.append(dict(filename=it['filename'],id=it['id'],date=it['date'],fold=it['fold'],arm=a,gt_count=len(it['gt']),tp=r['tp'],fp=r['fp'],fn=r['fn'],FN_G=[i+1 for i in r['fn_gt_indices']],FP_P=[i+1 for i in r['fp_prediction_indices']],image_sha256=it['image_sha256'],final_sha256=r['final_sha256'],link=links[it['id']]))
        for j,p in enumerate(r['predictions_native']):
            m=next((m for m in r['matches'] if m['prediction_index']==j),None)
            predrows.append(dict(filename=it['filename'],id=it['id'],arm=a,P=j+1,score=p['score'],x1=p['x1'],y1=p['y1'],x2=p['x2'],y2=p['y2'],matched_G=m['gt_index']+1 if m else None,iou=m['iou'] if m else None,max_iou=r['max_iou'][j],scored_FP=m is None))
for n,it in enumerate(baseline,1):
    r=it['arms'][ARMS[0]]
    checklist.append(dict(number=n,filename=it['filename'],fold=it['fold'],tp=r['tp'],fp=r['fp'],fn=r['fn'],FN_G=[j+1 for j in r['fn_gt_indices']],FP_P=[j+1 for j in r['fp_prediction_indices']],review_target_identity='',review_local_or_whole='',review_boundary='',review_evidence='',proposed_annotation_change='',reviewer='',review_date='',prediction_link=links[it['id']]))
csvwrite('current_metrics.csv',list(metrics.values()));csvwrite('historical_version_summary.csv',history);csvwrite('historical_seed_metrics.csv',seeds)
csvwrite('iou_comparison.csv',ious);csvwrite('all39_image_comparison.csv',flat);csvwrite('baseline17_review_checklist.csv',checklist);csvwrite('missed_GT_diagnosis.csv',missrows);csvwrite('predictions_native.csv',predrows)
csvwrite('current_fold_metrics.csv',folds);csvwrite('scale_descriptive.csv',scale_rows)
shutil.copyfile(HIST/'gt_miss_frequency.csv',TAB/'historical_gt_miss_frequency.csv')
shutil.copyfile(ROOT/'review/screen_GT_transitions.csv',TAB/'current_GT_transitions.csv')
shutil.copyfile(ROOT/'review/screen_procedural_pooled_metrics.csv',TAB/'procedural_diagnostic_metrics.csv')
for p in range(1,4):
    source=ROOT/f'review/prediction_view_20261020/error_review_20261020/baseline_all_errors_page{p}.png'
    shutil.copyfile(source,ASSETS/source.name);input_records.append(ent(source))

# Scientific comparison figures, all observations shown without significance tests.
sys.path.insert(0,r'C:\Users\DeepLearningGroup\.codex\skills\math-modeling\tools\figure\scripts')
from visual_qa import audit_layout
plt.rcParams.update({'font.family':'Arial','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','axes.unicode_minus':False})
COLORS=['#0072B2','#D55E00','#777777','#80459C'];HATCH=['','//','..','xx'];figure_checks=[]
def export(fig,name):
    issues=audit_layout(fig)
    assert not any(s=='FAIL' for s,m in issues),issues
    for ext in ['png','pdf','svg']:fig.savefig(FIG/f'{name}.{ext}',dpi=200,facecolor='white')
    with Image.open(FIG/f'{name}.png') as im:ImageOps.grayscale(im).convert('RGB').save(FIG/f'{name}_grayscale.png')
    figure_checks.append(dict(name=name,layout_issues=issues,actual_visual_review_pending=True))
    plt.close(fig)
fig,ax=plt.subplots(figsize=(10.2,5.6));fig.subplots_adjust(left=.09,right=.98,bottom=.24,top=.8)
for seed,marker,color,offset in [(26,'o','#0072B2',-.21),(42,'s','#D55E00',-.07),(2026,'^','#26724C',.07)]:
    vals=[100*float(next(s['f1'] for s in seeds if s['version']==h['version'] and int(s['seed'])==seed)) for h in history]
    ax.scatter(np.arange(6)+offset,vals,s=52,marker=marker,color=color,label=f'seed {seed}',zorder=3)
mean=[100*float(h['mean_f1']) for h in history];ax.scatter(np.arange(6)+.21,mean,marker='D',s=50,c='black',edgecolors='white',linewidths=.6,label='mean',zorder=4)
for i,h in enumerate(history):
    ymax=max(float(s['f1'])*100 for s in seeds if s['version']==h['version']);ax.text(i,ymax+5,f'{mean[i]:.2f}',ha='center',fontsize=11,fontweight='bold')
ax.set(ylim=(0,100),xlim=(-.5,5.5),ylabel='OOF detection F1 (%)',xticks=range(6),xticklabels=['v1\nBox 224','v2\nGeometry 224','v3\nReplay 224','v4\nReplay 448','v5\nAugment 448','v6\nPath pair 448']);ax.set_yticks(range(0,101,20));ax.grid(axis='y',alpha=.2)
fig.suptitle('Historical versions: all three fine-tuning seeds and their mean',y=.98,fontsize=15)
fig.legend(*ax.get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.54,.91),ncol=4,frameon=False)
fig.text(.09,.04,'39 historical images / 45 provided boxes; date-group OOF. Seeds within each version share its source.\nscore >= 0.3; strict IoU > 0.5. Points are fine-tuning repeats, not independent events.',fontsize=10,color='#394b59')
export(fig,'history_f1')
fig,(a,b)=plt.subplots(1,2,figsize=(11.5,5.6));fig.subplots_adjust(left=.075,right=.985,wspace=.25,bottom=.24,top=.8)
for i,arm in enumerate(ARMS):
    v=metrics[arm]['f1']*100;a.bar(i,v,color=COLORS[i],hatch=HATCH[i],edgecolor='black',linewidth=.5,label=['B00 Control','B01 Semantic','B10 LCN','B11 Both'][i]);a.text(i,v+2,f'{v:.2f}',ha='center',fontsize=11)
    vals=[metrics[arm][k] for k in ['tp','fp','fn']];xs=np.arange(3)+(i-1.5)*.19;b.bar(xs,vals,width=.18,color=COLORS[i],hatch=HATCH[i],edgecolor='black',linewidth=.5)
    for x,y in zip(xs,vals):b.text(x,y+.8,str(y),ha='center',fontsize=10)
a.set(ylim=(0,100),xticks=range(4),xticklabels=['B00','B01','B10','B11'],ylabel='F1 (%)',title='(a) Real OOF F1');a.grid(axis='y',alpha=.2)
b.set(ylim=(0,50),xticks=range(3),xticklabels=['TP','Unmatched FP','FN'],ylabel='Pooled count',title='(b) Real OOF counts');b.grid(axis='y',alpha=.2)
fig.suptitle('Latest factorial screen: seed 26, fixed outputs and matching',y=.98,fontsize=15)
fig.legend(*a.get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.1),ncol=4,frameon=False)
fig.text(.075,.035,'39 images / 45 provided boxes. FP means unmatched to the provided boxes; it is not expert-adjudicated natural error.',fontsize=10,color='#394b59')
export(fig,'current_factorial')
fig,ax=plt.subplots(figsize=(10.2,5.8));fig.subplots_adjust(left=.09,right=.98,bottom=.2,top=.73)
for arm,color,marker,style,label in zip(ARMS,COLORS,['o','s','^','D'],['-','--','-.',':'],['B00 Control','B01 Semantic','B10 LCN','B11 Both']):
    rs=[r for r in ious if r['arm']==arm];ax.plot([r['strict_iou'] for r in rs],[r['f1']*100 for r in rs],marker=marker,linestyle=style,color=color,label=label,linewidth=1.7,markersize=6)
ax.axvline(.5,color='#a5a5a5',lw=1,zorder=0);ax.text(.505,96,'main IoU = 0.5',fontsize=10,color='#555555')
ax.set(ylim=(-3,103),xlim=(.08,.92),xticks=[.1,.3,.5,.7,.9],yticks=list(range(0,101,20)),xlabel='Evaluation threshold: match only if IoU > threshold',ylabel='OOF detection F1 (%)');ax.grid(alpha=.2)
ax.legend(loc='lower left',bbox_to_anchor=(0,1.03),ncol=2,frameon=False)
fig.suptitle('IoU sensitivity: predictions and score threshold stay unchanged',y=.98,fontsize=15)
fig.text(.09,.04,'All four arms use score >= 0.3, NMS 0.3, seed 26. Changing evaluation tolerance is not a model improvement.\nAll ten pre-existing IoU thresholds are shown; no threshold is selected from this plot.',fontsize=10,color='#394b59')
export(fig,'iou_sensitivity')

font_records=[];exe=Path(r'C:\Program Files\MiKTeX\miktex\bin\x64\pdffonts.exe');assert exe.exists()
env=dict(os.environ);env['PATH']=os.pathsep.join(x for x in env.get('PATH','').split(os.pathsep) if Path(x).is_dir())
for name in ['history_f1','current_factorial','iou_sensitivity']:
    p=subprocess.run([str(exe),str(FIG/f'{name}.pdf')],capture_output=True,text=True,encoding='utf-8',errors='replace',env=env,timeout=30)
    (FIG/f'{name}_pdffonts.stdout.txt').write_text(p.stdout,'utf-8');(FIG/f'{name}_pdffonts.stderr.txt').write_text(p.stderr,'utf-8')
    assert p.returncode==0 and 'Type 3' not in p.stdout and 'Type3' not in p.stdout and 'TrueType' in p.stdout,p.stdout+p.stderr
    font_records.append(dict(name=name,returncode=p.returncode,actual_pdffonts=p.stdout,no_Type3=True))
save(OUT/'figure_program_audit.json',dict(figures=figure_checks,actual_PDF_font_calls=font_records,actual_visual_review_pending=True))
save(OUT/'figure_contract.json',dict(scope='Read-only internal scientific analysis, no new inference',population='39historical images/45GT/28dates',history='6versions x3 fine-tuning seeds, shared source; each seed pools39images before F1; all3points and mean',current='4arms x1seed26, fixedthresholds',iou='all10pre-existing strictIoU thresholds, scores/output boxes unchanged',uncertainty='No significance tests or event-level confidence intervals; n3fine-tuning spread only',figures=[dict(name='history_f1',source='tables/historical_seed_metrics.csv',units='F1percent'),dict(name='current_factorial',source='tables/current_metrics.csv',units='F1percent and counts'),dict(name='iou_sensitivity',source='tables/iou_comparison.csv',units='IoUthreshold and F1percent')],exports='Each figure PNG/PDF/SVG plus grayscalePNG; actual viewing recorded separately'))

# Report tables.
ht=[]
for h in history:
    vals=[next(s for s in seeds if s['version']==h['version'] and int(s['seed'])==n) for n in [26,42,2026]]
    ht.append([h['version']+' '+h['label']]+[pct(s['f1']) for s in vals]+[pct(h['mean_f1']),f'{100*float(h["sample_sd_f1"]):.2f}个百分点'])
ct=[]
for a in ARMS:
    m=metrics[a];ct.append([LABELS[a],m['tp'],m['fp'],m['fn'],pct(m['precision']),pct(m['recall']),pct(m['f1']),m['error_images']])
tt=[]
for a in ARMS[1:]:
    old=by;recover=lost=shared=0
    for it in items:
        b=set(it['arms'][ARMS[0]]['fn_gt_indices']);n=set(it['arms'][a]['fn_gt_indices']);recover+=len(b-n);lost+=len(n-b);shared+=len(b&n)
    ref=next(x for x in changes if x['arm']==a);assert (recover,lost,shared)==tuple(int(ref[k]) for k in ['recovered_control_misses','new_misses_of_control_detections','shared_misses'])
    tt.append([LABELS[a],recover,lost,shared,metrics[a]['fn']])
itbl=[[f'>{t:g}']+[pct(next(r['f1'] for r in ious if r['arm']==a and r['strict_iou']==t)) for a in ARMS] for t in thresholds]
dt=[]
for a in ARMS:
    ms=[m for m in missrows if m['arm']==a];n=sum(m['best_compatible_raw_score'] is not None for m in ms)
    assert all(m['best_compatible_raw_score']<.3 for m in ms if m['best_compatible_raw_score'] is not None)
    dt.append([LABELS[a],len(ms),n,len(ms)-n])
bt=[]
for n,it in enumerate(baseline,1):
    r=it['arms'][ARMS[0]];gn=','.join('G'+str(j+1) for j in r['fn_gt_indices']) or '—';pn=','.join('P'+str(j+1) for j in r['fp_prediction_indices']) or '—';notes=[]
    for v in r['miss_notes']:
        if v['compatible_raw_score'] is not None:notes.append(f'G{v["gt_index"]+1}兼容候选score {v["compatible_raw_score"]:.3f}')
        else:notes.append(f'G{v["gt_index"]+1} raw最大IoU {v["max_raw_iou"]:.3f}')
    for j in r['fp_prediction_indices']:notes.append(f'P{j+1} score {r["predictions_native"][j]["score"]:.3f}，最大IoU {r["max_iou"][j]:.3f}')
    bt.append([f'{n:02d}',case_link(it),f'{r["tp"]}/{r["fp"]}/{r["fn"]}',gn,pn,'；'.join(notes)])
allt=[]
for i,it in enumerate(items,1):
    cells=[]
    for a in ARMS:
        r=it['arms'][a];s=f'{r["tp"]}/{r["fp"]}/{r["fn"]}';cells.append('**'+s+'**' if r['fp'] or r['fn'] else s)
    allt.append([i,case_link(it),it['fold'],len(it['gt'])]+cells)
pt=[]
for a in ARMS:
    p=next(p for p in procedural if p['arm']==a);tp,fp,fn=[int(p[k]) for k in ['tp','fp','fn']];assert abs(2*tp/(2*tp+fp+fn)-float(p['f1']))<1e-14
    pt.append([LABELS[a],f'{tp}/{fp}/{fn}',pct(p['f1']),f'{float(p["negative_fp_per_image"]):.4f}',pct(metrics[a]['f1'])])
half=next(it for it in items if it['filename']=='N20080120G055940.jpg');halfrows=[]
for a in ARMS:
    r=half['arms'][a];assert (r['tp'],r['fp'],r['fn'])==(1,0,0)
    halfrows.append([LABELS[a],f'{r["predictions_native"][0]["score"]:.6f}',f'{r["matches"][0]["iou"]:.6f}','TP1 / FP0 / FN0'])

# Preserve source receipts, and create a separate report provenance binding.
save(OUT/'source_binding.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),inputs=input_records,original_images=image_sources,model_forwards=0,training_updates=0,labels_modified=False,historical_inputs_read_only=True,record_matching='Recomputed all156 source records and40arm-IoU aggregates from cached accepted native predictions',note='Current inventoried inputs checked against signed experiment manifest when present; later notes and historical digest separately SHA-recorded. This report does not replace experiment acceptance.'))
payload=dict(arms=ARMS,labels=LABELS,items=items)
(OUT/'comparison.html').write_text((OUT/'comparison_template.html').read_text('utf-8').replace('__DATA__',json.dumps(payload,ensure_ascii=False,separators=(',',':')).replace('</','<\\/')),'utf-8')
save(OUT/'comparison_data.json',{**payload,'items':[{k:v for k,v in it.items() if k!='image'} for it in items]})
ft=[['完整报告','[HTML](index.html) / [Markdown](涡旋极光定位阶段分析报告.md)'],['逐图对照','[39图×4组，156面板](comparison.html)'],['计分错误图库','[29图错误并集，默认原对照17图](../error_review_20261020/index.html)'],['本报告源表',f'tables目录内{len(list(TAB.glob("*.csv")))}份CSV；原图坐标、逐框分数、FN及版本全精度数据'],['图表','figures目录内3图×PNG/PDF/SVG及灰度PNG'],['实验训练绑定SHA','`e33a8cd959b3d824cabfe8891b3d96f6aaa23d47093a15535069499f0f733e4c`'],['共同预训练源SHA','`79e8d0e3460b8ca77fce9103a743bceb391b6456a19c8e4dde4eaae3f8115b6a`'],['本地数值复核SHA','`3ef39772395fe24e8af9a43baeeb880967dd79db6786675369e1d72dbef6523d`']]
replacements={'DATE':datetime.now().astimezone().strftime('%Y-%m-%d %H:%M %z'),'HISTORY_TABLE':table(['版本','seed26','seed42','seed2026','均值','样本标准差'],ht),'CURRENT_TABLE':table(['组别','TP','FP','FN','Precision','Recall','F1','有错误的图数'],ct),'TRANSITION_TABLE':table(['相对B00','找回旧漏框','新增漏框','共同漏框','最终FN'],tt),'IOU_TABLE':table(['严格IoU','B00','B01','B10','B11'],itbl),'MISS_DIAG_TABLE':table(['组别','FN总数','有兼容低分候选','raw top10无兼容框'],dt),'BASELINE_CASE_TABLE':table(['编号','图片/四版本对照','TP/FP/FN','漏检GT','未匹配预测','缓存中的直接证据'],bt),'ALL39_TABLE':table(['序号','文件名/打开图片','fold','GT数','B00','B01','B10','B11'],allt),'PROGRAM_TABLE':table(['方案','程序TP/FP/FN','程序F1','程序负图FP/image','真实F1'],pt),'HALF_TABLE':table(['方案','P1得分','IoU','计分'],halfrows),'FILE_TABLE':table(['内容','位置/标识'],ft)}
md=(OUT/'report_template.md').read_text('utf-8')
for k,v in replacements.items():md=md.replace('@@'+k+'@@',str(v))
md=md.replace('@@FOLD_TABLE@@',table(['留出折']+list(LABELS.values()),[[f'fold{f}']+[next(f'{r["tp"]}/{r["fp"]}/{r["fn"]} · {pct(r["f1"])}' for r in folds if r['arm']==a and r['fold']==f) for a in ARMS] for f in range(3)]))
assert not re.search(r'@@[A-Z_]+@@',md)
(OUT/'涡旋极光定位阶段分析报告.md').write_text(md,'utf-8')
body=markdown.markdown(md,extensions=['tables','fenced_code','toc','sane_lists'],extension_configs={'toc':{'permalink':False}})
css='''*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:#eef2f6;color:#1c2e3f;font:16px/1.85 "Microsoft YaHei",sans-serif}main{max-width:1160px;margin:auto;padding:36px 50px;background:white}h1{font-size:30px;line-height:1.45;border-bottom:3px solid #176b9b;padding-bottom:22px}h2{font-size:23px;border-bottom:1px solid #ccd7df;padding-bottom:9px;margin-top:45px;scroll-margin-top:70px}h3{font-size:19px;margin-top:28px}a{color:#075f9d;overflow-wrap:anywhere}p,li{overflow-wrap:anywhere}li{margin:6px 0}table{border-collapse:collapse;width:100%;font-size:14px;line-height:1.65;margin:20px 0}th,td{text-align:left;vertical-align:top;padding:10px 12px;border-bottom:1px solid #d3dde5}th{background:#e8f0f6}tr:nth-child(even){background:#f6f9fb}.table-wrap{overflow:auto}img{width:100%;height:auto;display:block;margin:20px auto;border:1px solid #e2e8ee}strong{color:#132c42}code{font-size:13px;overflow-wrap:anywhere;white-space:normal}details{border:1px solid #b8c7d3;padding:14px;margin:20px 0}summary{cursor:pointer;font-weight:bold}header{position:sticky;top:0;z-index:3;background:#17334c;color:white;padding:9px 20px;display:flex;gap:18px;align-items:center;flex-wrap:wrap;font-size:14px}header a{color:#fff}button{font:inherit;background:#fff;border:0;border-radius:4px;padding:6px 12px;color:#17334c;cursor:pointer}.toc{border:1px solid #c8d6e2;background:#f7fafc;padding:14px 22px}.toc ul{list-style:none;padding-left:16px}.toc>ul{padding:0}.toc li{margin:3px 0}.lead{padding:15px;background:#e7f1f7;border-left:4px solid #176b9b}.assets{background:#f8fafc;padding:10px}@media(max-width:760px){main{padding:18px 16px}h1{font-size:25px}h2{font-size:21px}table{font-size:13px;min-width:620px}td,th{padding:8px}header{position:static}}@media print{body{background:white;font-size:10pt;line-height:1.65}header{display:none}main{padding:0;max-width:none}h1{font-size:22pt}h2{font-size:15pt;break-after:avoid}h3{break-after:avoid}tr,img{break-inside:avoid}.table-wrap{overflow:visible}table{font-size:8pt;min-width:0}td,th{padding:5px}a{text-decoration:none;color:inherit}.toc{display:none}details:not([open]){display:none}@page{size:A4;margin:17mm}}'''
toc=markdown.Markdown(extensions=['toc','tables'],extension_configs={'toc':{'toc_depth':'2-3'}});toc.convert(md)
first_section=body.index('<h2')
body=body[:first_section]+'<details class="contents"><summary>目录：16节分析与参考文献（点击展开）</summary>'+toc.toc+'</details><div class="lead">阅读顺序：第5–7节看版本与IoU，第8–10节对照图片，第11–13节分析迁移与下一轮草案。所有分数保留旧GT和固定阈值。</div>'+body[first_section:]
full='<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>涡旋极光定位阶段分析报告</title><style>'+css+'</style></head><body><header><strong style="color:white">阶段分析报告</strong><a href="comparison.html">39图四版本预测</a><a href="../error_review_20261020/index.html">全部计分错误</a><a href="report_bundle.zip">下载报告包</a><button onclick="window.print()">打印 / 保存PDF</button></header><main>'+body+'</main></body></html>'
full=full.replace('<table>','<div class="table-wrap"><table>').replace('</table>','</table></div>')
(OUT/'index.html').write_text(full,'utf-8')
save(OUT/'numeric_report_checks.json',dict(status='PASS',records_rechecked=156,images_checked=39,provided_GT=45,date_groups=28,IoU_aggregates_recomputed=40,historical_seed_rows_recomputed=18,real_error_union_images=29,error_arm_image_rows=sum(m['error_images'] for m in metrics.values()),baseline17_case_order=[it['filename'] for it in baseline],low_score_diagnosis=dt,all39_table_rows=len(items),native_prediction_rows=len(predrows),new_inference=0,new_updates=0,existing_models_labels_or_results_modified=False,rendering_pending=True))
print(json.dumps(dict(status='BUILT_PENDING_ACTUAL_VISUAL_QA',output=str(OUT),csv_files=len(list(TAB.glob('*.csv'))),new_forward=0,new_training=0,figure_layout=figure_checks),ensure_ascii=False))
