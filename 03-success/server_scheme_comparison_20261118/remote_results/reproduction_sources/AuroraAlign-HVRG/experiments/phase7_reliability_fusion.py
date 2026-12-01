"""Low-capacity gate admitted by inner-validation evidence, never test performance."""
import json,os,sys,pickle
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'experiments'))
from hvrg_utils.common import P,ensure_dirs,load_config,save_json,save_csv
from hvrg_utils.protocol import PROTOCOL,uniform_proposals,checked_crop
from data.bundle import load_bundle
from evaluation.reranking import evaluate,choose_lambda,summarize
from phase6_frozen_reranking import load_inputs,build_fold
OUT=P()['out_results']/'phase7'
FEATURES=['agree_LC','agree_CH','uncertainty_words','global_conflict','margin','contrast','edge_truncation','description_words']

def training_target(before,after):
    # A rank change of an arbitrary (possibly wrong) patch is NOT a benefit label.
    return int(float(after['best_iou'].iloc[0])>float(before['best_iou'].iloc[0])+1e-9)

def main():
 p=ensure_dirs();OUT.mkdir(parents=True,exist_ok=True)
 admission=json.loads((p['out_results']/'phase6/gate_admission.json').read_text())
 if admission.get('protocol')!=PROTOCOL or admission.get('scope')!='inner_validation_only':raise ValueError('Invalid gate admission evidence')
 if not admission.get('passed'):
  save_json(OUT/'summary.json',dict(protocol=PROTOCOL,status='skipped_by_gate2',reason='No inner-validation gain over D8 and shuffled/generic controls'))
  print('GATE_SKIPPED_BY_GATE2');return
 data=load_bundle(with_candidates=True);cand=data.candidates
 props=uniform_proposals(pd.read_csv(p['out_proposals']/'proposals_selected.csv'))
 W,E,D,G,generic,margin=load_inputs(p,data);lookup=W[W.condition!='H9'].set_index(['image_id','proposal_id','condition']);paths=data.man.set_index('image_id').original_image
 seed=int(os.environ.get('HVRG_SEED','0'));fold_results=[];prediction_rows=[];gate_rows=[]
 for fold in sorted(data.inner):
  tr,inner,test,pool,score_map,_=build_fold(data,props,fold,D,G,generic,margin)
  features=[]
  for iid,rows in pool.items():
   with Image.open(paths[iid]) as source:
    image=source.convert('L')
    for row in rows:
     r=cand.idx.iloc[row];key=(iid,str(r.patch_id));obs=lookup.loc[(iid,r.patch_id,'H')]
     box=r[['xmin','ymin','xmax','ymax']].to_list();patch,_,_=checked_crop(image,box)
     pixels=np.asarray(patch,float);contrast=float(np.percentile(pixels,90)-np.percentile(pixels,10))/255
     unc=str(lookup.loc[(iid,r.patch_id,'L'),'uncertain_features']).lower()
     conflict=str(obs.global_context_conflict).strip().lower() in {'true','yes','present','conflict'}
     features.append(dict(image_id=iid,row=int(row),agree_LC=float(E['L'][key]@E['C'][key]),agree_CH=float(E['C'][key]@E['H'][key]),uncertainty_words=sum(t in unc for t in ['unclear','uncertain','ambiguous','limited']),global_conflict=int(conflict),margin=D['H'][key],contrast=contrast,edge_truncation=float(obs.edge_truncated),description_words=len(obs.local_description.split())))
  F=pd.DataFrame(features);training=F[F.image_id.isin(tr)].copy();targets=[]
  for _,r in training.iterrows():
   iid=r.image_id;before=score_map([iid],'H0',0,'B');after={iid:dict(before[iid])}
   fused=score_map([iid],'H7',1,'B');after[iid][int(r.row)]=fused[iid][int(r.row)]
   if iid in data.gt:target=training_target(evaluate([iid],cand,before,data.gt),evaluate([iid],cand,after,data.gt))
   else:target=0  # raising an image-level negative does not recover a target
   targets.append(target)
  training['target']=targets
  save_csv(OUT/f'training_labels_fold{fold}_seed{seed}.csv',training)
  if len(set(targets))<2:
   save_json(OUT/f'fold{fold}_seed{seed}_status.json',dict(status='skipped_single_target_class'));continue
  scaler=StandardScaler().fit(training[FEATURES]);clf=LogisticRegression(C=float(load_config('fusion')['gate']['C']),max_iter=500,class_weight='balanced',random_state=seed).fit(scaler.transform(training[FEATURES]),targets)
  with (p['out_ckpt']/f'gate_fold{fold}_seed{seed}.pkl').open('wb') as f:pickle.dump(dict(model=clf,scaler=scaler,features=FEATURES,training_images=tr,protocol=PROTOCOL),f)
  F['learned']=clf.predict_proba(scaler.transform(F[FEATURES]))[:,1]
  F['rule']=((F.agree_LC>.7)&(F.global_conflict==0)).astype(float)
  F['visual']=((F.contrast>.1)&(F.edge_truncation==0)).astype(float)
  F['random']=np.random.default_rng(seed+fold).random(len(F));F['none']=1.
  gate_rows.extend(F.assign(evaluation_fold=fold,seed=seed).to_dict('records'))
  for name in ['none','rule','learned','random','visual']:
   def maps(images,lam):
    base=score_map(images,'H0',0,'B');fused=score_map(images,'H7',1,'B')
    for iid in images:
     for _,r in F[F.image_id==iid].iterrows():
      row=int(r.row);base[iid][row]+=lam*float(r[name])*(fused[iid][row]-base[iid][row])
    return base
   lam,thr,obj=choose_lambda(load_config('fusion')['fusion']['lambda_grid'],lambda x:evaluate(inner,cand,maps(inner,x),data.gt))
   pred=evaluate(test,cand,maps(test,lam),data.gt,thr)
   fold_results.append(dict(fold=fold,seed=seed,gate=name,lambda_value=lam,threshold=thr,validation_recall=obj[0],**summarize(pred)))
   prediction_rows.extend(pred.assign(fold=fold,seed=seed,gate=name).to_dict('records'))
 if fold_results:save_csv(OUT/'gated_selected.csv',fold_results)
 if prediction_rows:save_csv(OUT/'gated_per_image.csv',prediction_rows)
 if gate_rows:save_csv(OUT/'gate_features.csv',gate_rows)
 save_json(OUT/'summary.json',dict(protocol=PROTOCOL,status='executed' if fold_results else 'skipped_single_target_class',completed_folds=sorted({r['fold'] for r in fold_results}),seed=seed))
 print('GATE_V2_DONE')
if __name__=='__main__':main()
