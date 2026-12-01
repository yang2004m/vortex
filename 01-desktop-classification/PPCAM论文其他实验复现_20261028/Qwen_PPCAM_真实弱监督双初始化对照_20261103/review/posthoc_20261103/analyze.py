"""CPU analysis from completed serialized predictions/history; no model loads."""
import json,csv,sys,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[2];RUN=ROOT/'runs/20261103_150535_399671';OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT));from metrics import matching,iou
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    assert read(RUN/'supervisor_exit.json')['exit_code']==0 and read(RUN/'integrity_audit.json')['status']=='PASS'
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    helper=Path('C:/Users/DeepLearningGroup/.codex/skills/math-modeling/tools/figure/scripts');sys.path.insert(0,str(helper))
    from setup_style import setup_style
    from visual_qa import audit_layout
    setup_style(journal='general',lang='en',use_sciplots=False)
    data=[];init_checks={};result={};fields=['arm','epoch','updates','real_val_macro_f1','real_val_bce','synthetic_val_mask_bce','synthetic_val_grid_f1','synthetic_val_box_f1']
    for arm,prior in [('original_init','baseline'),('C_init','C_mask')]:
        p=RUN/arm;h=read(p/'history.json');s=read(p/'summary.json');metrics={}
        for prefix in ['initial','selected','final']:
            metrics[prefix]={k:read(p/f'{prefix}_{k}_metrics.json') for k in ['synthetic_test','real_known','real_unboxed']}
        for x in h:data.append(dict(zip(fields,[arm,x['epoch'],x['updates'],x['real_validation_classification']['macro_f1'],x['real_validation_bce'],x['source_validation_spatial']['balanced_bce'],x['source_validation_spatial']['grid_classification']['f1'],x['source_validation_box_diagnostic_fixed05']['f1']])))
        old=ROOT.parent/next(x.name for x in ROOT.parent.iterdir() if x.is_dir() and x.name.startswith('Qwen_PPCAM_C') and x.name.endswith('20261103'))/'runs/20261103_130142_288652'/prior
        init_checks[arm]={}
        for name in ['synthetic_test','real_known','real_unboxed']:
            a=np.load(p/f'initial_{name}_raw.npz');b=np.load(old/f'{name}_raw.npz');init_checks[arm][name]={k:bool(np.array_equal(a[k],b[k])) for k in a.files};assert all(init_checks[arm][name].values())
        before=read(p/'initial_real_known_predictions.json');after=read(p/'selected_real_known_predictions.json');paired={'lost_matches':[],'gained_matches':[],'same_match_count':0}
        for a,b in zip(before,after):
            assert a['id']==b['id'] and a['known_boxes']==b['known_boxes']
            n0=matching([v['xyxy'] for v in a['predictions']],a['known_boxes']);n1=matching([v['xyxy'] for v in b['predictions']],b['known_boxes'])
            key='gained_matches' if n1>n0 else 'lost_matches' if n1<n0 else None
            if key:paired[key].append({'id':a['id'],'initial_matches':n0,'selected_matches':n1,'image':a['image']})
            else:paired['same_match_count']+=1
        result[arm]={'summary':s,'metrics':metrics,'paired_known_match_changes':paired}
    with (OUT/'epochs.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(data)
    profile={'rows':len(data),'groups':{a:sum(r['arm']==a for r in data) for a in result},'columns':{k:{'type':'categorical' if k=='arm' else 'numeric','missing':sum(r[k] is None for r in data)} for k in fields},
        'epoch_observations_not_independent_runs':True,'random_seeds':1,'all_finite':all(np.isfinite(r[k]) for r in data for k in fields if k!='arm')}
    contract={'claim':'Show classification selection trajectories alongside synthetic spatial/box preservation without equating these metrics.',
        'panels':['real validation macro F1','real validation BCE','synthetic validation mask BCE','synthetic validation box F1'],
        'layout':'2x2 quantitative grid','backend':'matplotlib','purpose':'internal experiment diagnosis, no journal target',
        'exports':'10x7 inch, PNG300dpi and text-editable SVG; grayscale preview; source CSV',
        'chart_selection':'line + markers because epochs are ordered; table for final metrics; no mean bars/CI from single-seed history',
        'statistics':'one seed, two matched schedules; repeated epochs are dependent; no significance claim'}
    (OUT/'data_profile.json').write_text(json.dumps(profile,indent=2),encoding='utf-8');(OUT/'figure_contract.json').write_text(json.dumps(contract,indent=2),encoding='utf-8')
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    specs=[('real_val_macro_f1','Real validation: classification macro F1',True),('real_val_bce','Real validation: classification BCE',False),('synthetic_val_mask_bce','Synthetic validation: semantic mask BCE',False),('synthetic_val_box_f1','Synthetic validation: box F1 (map threshold 0.5)',True)]
    for ax,(key,title,ratio) in zip(axes.flat,specs):
        for arm,color,marker,ls in [('original_init','#0072B2','o','-'),('C_init','#D55E00','s','--')]:
            rr=[r for r in data if r['arm']==arm];ax.plot([r['epoch'] for r in rr],[r[key] for r in rr],color=color,marker=marker,linestyle=ls,label=arm)
        ax.set_title(title,fontsize=10);ax.set_xlabel('Adaptation epoch (0 = initialization)');ax.set_ylabel('F1' if ratio else 'BCE');ax.set_xlim(-.2,10.2);ax.set_xticks([0,2,4,6,8,10]);ax.grid(alpha=.2)
        if ratio:ax.set_ylim(0,1)
        else:ax.set_ylim(bottom=0)
        ax.legend(fontsize=8)
    fig.suptitle('Matched real weak-supervision adaptation | one seed; no real box-based selection',fontsize=12)
    issues=audit_layout(fig);assert not any(i[0]=='FAIL' for i in issues),issues
    fig.savefig(OUT/'adaptation_curves.png',dpi=300);fig.savefig(OUT/'adaptation_curves.svg');plt.close(fig)
    Image.open(OUT/'adaptation_curves.png').convert('L').save(OUT/'adaptation_curves_gray.png',dpi=(300,300))
    (OUT/'evidence.json').write_text(json.dumps({'results':result,'initial_outputs_bitwise_match_prior':init_checks,'curve_layout_issues':issues,'new_model_forwards':0,'updates':0},ensure_ascii=False,indent=2),encoding='utf-8')
    rows=read(RUN/'review/results.json');print(json.dumps(rows,ensure_ascii=True,indent=2))
    print('POSTHOC CPU EVIDENCE SAVED',flush=True)
if __name__=='__main__':main()
