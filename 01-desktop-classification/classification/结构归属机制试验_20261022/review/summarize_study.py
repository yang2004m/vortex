"""Fixed post-run tables and visual QA candidates; never trains or selects weights."""
from pathlib import Path
import os
import sys
import json
import csv
import hashlib
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
os.environ['MPLCONFIGDIR']=str(ROOT/'review/mpl_cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
sys.path.insert(0,r'C:\Users\DeepLearningGroup\.codex\skills\math-modeling\tools\figure\scripts')
from visual_qa import audit_layout
plt.rcParams.update({'font.size':8,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def save(fig,base):
    fig.canvas.draw()
    issues=audit_layout(fig)
    base.with_name(base.name+'_layout_audit.json').write_text(json.dumps(issues,indent=2),encoding='utf-8')
    assert not any(level=='FAIL' for level,message in issues),issues
    for fmt in ('png','pdf','svg'):fig.savefig(base.with_suffix('.'+fmt),dpi=300)
    plt.close(fig)
    with Image.open(base.with_suffix('.png')) as im:im.convert('L').save(base.with_name(base.name+'_gray').with_suffix('.png'),dpi=(300,300))

def aggregate_main(prob,d):
    records=[]
    for f in range(len(prob)):
        r={}
        for view in (0,1):
            ids=d['main_id'][f,view];valid=d['valid'][f,view]
            for key in np.unique(ids[valid]):
                if key<0:continue
                sel=valid&(ids==key);w=d['weight'][f,view,sel]
                r[(view,int(key))]=float(np.average(prob[f,view,sel],weights=w))
        records.append(r)
    return records

if __name__=='__main__':
    protocol=read(ROOT/'protocol.json');status=read(ROOT/'results/pipeline_status.json')
    assert status['status']=='computations_complete_pending_review'
    assert status['committed_updates']==9000
    out=ROOT/'reports';out.mkdir(exist_ok=True)
    figures=out/'figures';figures.mkdir(exist_ok=True)
    rows=[];metric_index={};metas={}
    for seed in protocol['train']['seeds']:
        for arm in protocol['train']['arms']:
            run=ROOT/'results/runs'/arm/f'seed_{seed}'
            metrics=read(run/'metrics.json');meta=read(run/'prediction_metadata.json')
            assert sha(run/'test_predictions.npz')==meta['predictions_sha256']
            metas[(seed,arm)]=meta
            for split,m in metrics.items():
                metric_index[(seed,arm,split)]=m
                rows.append(dict(seed=seed,arm=arm,split=split,train_seconds=meta['train_seconds'],**m))
    write_csv(out/'all_metrics.csv',rows)
    means=[]
    for split in ('test','test_long','test_split','test_appearance'):
        for arm in ('A','B','C'):
            r=dict(split=split,arm=arm,seeds=3)
            for key in ('membership_f1','membership_precision','membership_recall','class_accuracy','changed_main_joint_accuracy','stable_main_disagreement'):
                values=[metric_index[(seed,arm,split)][key] for seed in protocol['train']['seeds']]
                r[key]=float(np.mean(values)) if all(v is not None for v in values) else None
            means.append(r)
    write_csv(out/'mean_metrics.csv',means)
    gates=[]
    for split in protocol['evaluation']['candidate_gate']['splits_each_must_pass']:
        delta=[metric_index[(s,'C',split)]['changed_main_joint_accuracy']-metric_index[(s,'B',split)]['changed_main_joint_accuracy'] for s in protocol['train']['seeds']]
        df1=[metric_index[(s,'C',split)]['membership_f1']-metric_index[(s,'B',split)]['membership_f1'] for s in protocol['train']['seeds']]
        gates.append(dict(split=split,changed_joint_deltas=delta,mean_changed_joint_delta=float(np.mean(delta)),
                          f1_deltas=df1,mean_f1_delta=float(np.mean(df1)),positive_seeds=sum(v>0 for v in delta),
                          passed=bool(np.mean(delta)>=.05 and np.mean(df1)>=0 and sum(v>0 for v in delta)>=2)))
    decision={'candidate':'C','primary_comparator':'B','per_split':gates,'gate_passed':all(g['passed'] for g in gates),
              'real_image_use':0,'scope':protocol['scope'],'novelty_established':False,
              'next_training_authorized_by_this_result':False}
    (out/'decision.json').write_text(json.dumps(decision,indent=2),encoding='utf-8')

    drift=[]
    with np.load(ROOT/'data/test.npz') as zz:base_data={k:zz[k] for k in zz.files}
    for variant in ('test_split','test_appearance'):
        with np.load(ROOT/'data'/(variant+'.npz')) as zz:variant_data={k:zz[k] for k in zz.files}
        for seed in protocol['train']['seeds']:
            for arm in ('A','B','C'):
                with np.load(ROOT/'results/runs'/arm/f'seed_{seed}'/'test_predictions.npz') as z:
                    base=aggregate_main(z['test__member_prob'],base_data)
                    altered=aggregate_main(z[variant+'__member_prob'],variant_data)
                errors=[];flips=[]
                for a,b in zip(base,altered):
                    assert set(a)==set(b)
                    errors += [abs(a[k]-b[k]) for k in a]
                    flips += [(a[k]>=.5)!=(b[k]>=.5) for k in a]
                drift.append(dict(seed=seed,arm=arm,variant=variant,mean_probability_drift=float(np.mean(errors)),
                                  threshold_flip_rate=float(np.mean(flips)),physical_main_comparisons=len(errors)))
    write_csv(out/'perturbation_drift.csv',drift)

    contract={'purpose':'Show every optimization-seed result, not a mean-only performance claim.',
              'data_profile':{'run_count':9,'optimization_seeds':3,'shared_data':True,'missing':0},
              'panels':'test and test_long, ownership F1 and changed-main two-view joint accuracy',
              'statistics':'No error bars or significance claims. Thin lines connect paired seed repetitions only, not continuous categories.',
              'case_selection':'test family0, seed26, B and C, both views, fixed before results',
              'export':{'formats':['png','pdf','svg'],'dpi':300,'font':'DejaVu Sans TrueType'}}
    (figures/'figure_contract.json').write_text(json.dumps(contract,indent=2),encoding='utf-8')
    fig,axes=plt.subplots(2,2,figsize=(7.2,5.0),layout='constrained')
    colors=['#0072B2','#D55E00','#009E73'];markers=['o','s','^']
    for row,split in enumerate(('test','test_long')):
        for col,key in enumerate(('membership_f1','changed_main_joint_accuracy')):
            ax=axes[row,col]
            for i,seed in enumerate(protocol['train']['seeds']):
                yy=[metric_index[(seed,arm,split)][key] for arm in ('A','B','C')]
                ax.plot(range(3),yy,color=colors[i],marker=markers[i],lw=.7,ms=4,label=f'Seed {seed}')
            ax.set(xticks=[0,1,2],xticklabels=['A: class','B: members','C: paired'],ylim=(-.025,1.04),
                   title=f'{split}: '+('membership F1' if col==0 else 'changed-member joint accuracy'))
            ax.set_yticks([0,.25,.5,.75,1]);ax.spines[['top','right']].set_visible(False)
    axes[0,0].legend(frameon=False,fontsize=7)
    fig.supxlabel('Synthetic oracle-primitive probe. Lines indicate paired optimization seeds; no real-aurora F1.',fontsize=8)
    save(fig,figures/'paired_results')

    case_rows=[]
    fig,axes=plt.subplots(2,2,figsize=(7.2,4.6),layout='constrained')
    x=base_data['x'][0];valid=base_data['valid'][0];truth=base_data['target'][0]>.5
    for row,arm in enumerate(('B','C')):
        with np.load(ROOT/'results/runs'/arm/'seed_26/test_predictions.npz') as z:probs=z['test__member_prob'][0]
        for view in (0,1):
            ax=axes[row,view]
            for n in np.flatnonzero(valid[view]):
                points=(x[view,n,:16].reshape(8,2)+1)/2
                actual=probs[view,n]>=.5;t=truth[view,n]
                if t and actual:color,style,lw='#0072B2','-',1.6
                elif actual:color,style,lw='#D55E00','-.',1.6
                elif t:color,style,lw='#222222','--',1.2
                else:color,style,lw='#bbbbbb','-',.6
                ax.plot(points[:,0],points[:,1],color=color,ls=style,lw=lw)
                if x[view,n,23]>.5:ax.plot(*points[0],marker='*',color='#000000',ms=8)
                if x[view,n,24]>.5:ax.plot(*points[-1],marker='s',mfc='none',mec='#000000',ms=6)
                case_rows.append(dict(arm=arm,seed=26,family=0,view=view,node=int(n),probability=float(probs[view,n]),
                                      target=int(t),prediction=int(actual),main_id=int(base_data['main_id'][0,view,n])))
            ax.set(xlim=(0,1),ylim=(0,1),xticks=[0,.5,1],yticks=[0,.5,1],title=f'{arm}, fixed test family0, view{view}')
            ax.set_aspect('equal',adjustable='box');ax.spines[['top','right']].set_visible(False)
    fig.supxlabel('Blue solid: correct member. Orange dash-dot: extra. Dark dashed: missed. Gray: other.',fontsize=8)
    save(fig,figures/'fixed_case')
    write_csv(out/'fixed_case_source.csv',case_rows)
    manifest={str(p.relative_to(ROOT)):sha(p) for p in out.rglob('*') if p.is_file()}
    (ROOT/'review/report_artifacts.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps({'decision':decision,'means':means},indent=2))
