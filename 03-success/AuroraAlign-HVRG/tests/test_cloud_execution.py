"""Durability and independent-image accounting for the one-off cloud runner."""
import importlib.util,json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

ROOT=Path(__file__).resolve().parents[1]

def module(name):
 spec=importlib.util.spec_from_file_location(name,ROOT/'cloud_deploy'/f'{name}.py')
 loaded=importlib.util.module_from_spec(spec);spec.loader.exec_module(loaded)
 return loaded

def test_shared_cache_merge_preserves_newer_seed_history(tmp_path):
 driver=module('run_cloud');source=tmp_path/'older.jsonl';target=tmp_path/'newer.jsonl'
 old=dict(key='a',attempt=1,raw_response='first')
 new=dict(key='b',attempt=1,raw_response='second')
 source.write_text(json.dumps(old)+'\n');target.write_text(json.dumps(old)+'\n'+json.dumps(new)+'\n')
 driver.merge_history(source,target)
 assert len(target.read_text().splitlines())==2
 driver.merge_history(target,source)
 assert len(source.read_text().splitlines())==2

def test_shared_cache_refuses_conflicting_same_input_outputs(tmp_path):
 driver=module('run_cloud');source=tmp_path/'a.jsonl';target=tmp_path/'b.jsonl'
 source.write_text(json.dumps(dict(key='same',attempt=1,raw_response='one'))+'\n')
 target.write_text(json.dumps(dict(key='same',attempt=1,raw_response='another'))+'\n')
 with pytest.raises(ValueError):driver.merge_history(source,target)

def test_three_seed_statistics_do_not_count_seed_repeats_as_independent_images(tmp_path):
 aggregate=module('aggregate_results');aggregate.PROJECT=tmp_path
 from phase6_frozen_reranking import METHODS
 frames=[]
 for seed in range(3):
  base=tmp_path/'runs'/f'corrected_v2_seed{seed}'/'results';(base/'phase6').mkdir(parents=True);(base/'phase7').mkdir()
  folds=[];predictions=[]
  for setting in ['A','B']:
   for method in METHODS:
    if setting=='B' and method in ['H2','H3','H4']:continue
    for fold in range(5):
     iou=.5+.1*seed if method=='H7' else .5
     folds.append(dict(setting=setting,method=method,fold=fold,seed=seed,**{'recall@5_iou0.5':1.,'recall@1_iou0.5':1.,'recall@5_iou0.75':0.,'mean_best_iou@5':iou,'fpr':0.}))
     for positive in [0,1]:
      predictions.append(dict(setting=setting,method=method,fold=fold,seed=seed,image_id=f'{positive}_{fold}',is_positive=positive,predicted_positive=bool(positive),best_iou=iou if positive else np.nan,**{'hit@.5':positive,'hit1@.5':positive,'hit@.75':0}))
  pd.DataFrame(folds).to_csv(base/'phase6/reranking_folds.csv',index=False)
  pd.DataFrame(predictions).to_csv(base/'phase6/reranking_per_image.csv',index=False)
  (base/'phase7/summary.json').write_text('{"status":"skipped_by_gate2"}')
 (tmp_path/'data/manifests').mkdir(parents=True)
 pd.DataFrame([dict(image_id=f'{p}_{f}',date_group=f'event{f}') for p in [0,1] for f in range(5)]).to_csv(tmp_path/'data/manifests/region_manifest.csv',index=False)
 aggregate.main()
 paired=pd.read_csv(tmp_path/'runs/cloud_summary/paired_seed_average.csv')
 row=paired[(paired.a=='H7')&(paired.b=='H0')].iloc[0]
 assert row.n_obs==5 and row.n_groups==5  # not fifteen seed-image observations
 assert np.isclose(row['mean'],.1)
