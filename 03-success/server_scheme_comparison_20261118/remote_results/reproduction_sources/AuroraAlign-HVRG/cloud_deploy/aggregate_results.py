"""Aggregate actual three-seed predictions without treating seeds as independent images."""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT/'src'));sys.path.insert(0,str(PROJECT/'experiments'))
from hvrg_utils.common import save_csv,save_json
from evaluation.metrics import cluster_bootstrap
from phase8_full_cv import completeness

def main():
 frames=[];folds=[];gates=[]
 for seed in range(3):
  root=PROJECT/'runs'/f'corrected_v2_seed{seed}'
  frame=pd.read_csv(root/'results/phase6/reranking_per_image.csv')
  if set(frame.seed)!={seed}:raise ValueError('Seed identity mismatch')
  frames.append(frame);folds.append(pd.read_csv(root/'results/phase6/reranking_folds.csv'))
  gates.append(dict(seed=seed,**json.loads((root/'results/phase7/summary.json').read_text())))
 F=pd.concat(folds,ignore_index=True);PI=pd.concat(frames,ignore_index=True)
 check=completeness(F)
 if not check['complete_three_seed_study']:raise ValueError('Missing fold/method/seed results')
 out=PROJECT/'runs/cloud_summary';out.mkdir(parents=True,exist_ok=True)
 save_csv(out/'all_folds.csv',F);save_csv(out/'all_per_image.csv',PI)
 metrics=['recall@5_iou0.5','recall@1_iou0.5','recall@5_iou0.75','mean_best_iou@5','fpr']
 macro=F.groupby(['setting','method'])[metrics].mean().reset_index();save_csv(out/'macro_over_folds_and_seeds.csv',macro)
 records=[]
 for (setting,method),g in PI.groupby(['setting','method']):
  pos=g[g.is_positive==1];neg=g[g.is_positive==0]
  image=pos.groupby('image_id')[['hit@.5','hit1@.5','hit@.75','best_iou']].mean()
  records.append(dict(setting=setting,method=method,n_unique_positive_images=len(image),seeds=3,recall5_iou05=float(image['hit@.5'].mean()),recall1_iou05=float(image['hit1@.5'].mean()),recall5_iou075=float(image['hit@.75'].mean()),mean_best_iou=float(image.best_iou.mean()),fpr=float(neg.groupby('image_id').predicted_positive.mean().mean())))
 micro=pd.DataFrame(records);save_csv(out/'image_micro_seed_average.csv',micro)
 man=pd.read_csv(PROJECT/'data/manifests/region_manifest.csv');events=dict(zip(man.image_id,man.date_group.astype(str)))
 paired=[]
 for a,b,setting in [('H7','H0','B'),('H7','H6','B'),('H7','H8','B'),('H7','H9','B'),('H7','H10','B'),('H4','H3','A')]:
  sub=PI[(PI.setting==setting)&(PI.is_positive==1)]
  A=sub[sub.method==a].set_index(['seed','image_id']).best_iou
  B=sub[sub.method==b].set_index(['seed','image_id']).best_iou
  delta=(A-B).groupby('image_id').mean()
  stats=cluster_bootstrap(delta.to_numpy(),np.array([events[i] for i in delta.index]))
  paired.append(dict(a=a,b=b,setting=setting,**stats,seed_handling='paired differences averaged per image before resampling groups'))
 save_csv(out/'paired_seed_average.csv',paired)
 save_json(out/'completion.json',dict(status='completed',**check,gates=gates,expert_verified=False,event_identity_caveat='date_group grouping retained; physical events for undated images not independently verified'))
 summary=['# 云端三种子运行结果','', '已实际完成三个种子、五个外层折的修正协议；门控可能按内层准入规则跳过。','', '## 图像微平均（先对每张图平均三个种子）','',micro.to_string(index=False),'', '## 配对差异（种子先在图内平均）','',pd.DataFrame(paired).to_string(index=False),'','全部描述仍非专家真值；缺失日期样本的事件独立性未核实。不能把自动格式合格率当作视觉准确率。性能结论应依据真实表格，不预设HVRG有效或无效。']
 (out/'CLOUD_RESEARCH_RESULTS_中文.md').write_text('\n'.join(summary),encoding='utf-8')
 print('THREE_SEED_AGGREGATION_COMPLETE',flush=True)

if __name__=='__main__':main()
