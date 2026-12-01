"""Check every expected cell; one seed is not a completed three-seed study."""
import sys,json
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from hvrg_utils.common import P,ensure_dirs,save_json

def completeness(frame):
 from phase6_frozen_reranking import METHODS
 expected={(setting,m,f) for setting in ['A','B'] for m in METHODS if setting=='A' or m not in ['H2','H3','H4'] for f in range(5)}
 per_seed={}
 for seed,g in frame.groupby('seed'):
  cells=set(zip(g.setting,g.method,g.fold))
  per_seed[int(seed)]=len(g)==len(cells) and cells==expected
 return dict(per_seed=per_seed,complete_three_seed_study=set(per_seed)=={0,1,2} and all(per_seed.values()))

def main():
 sys.path.insert(0,str(ROOT/'experiments'))
 p=ensure_dirs();M=pd.read_csv(p['out_results']/'phase6/reranking_folds.csv');check=completeness(M)
 save_json(p['out_results']/'phase8/full_cv_check.json',check)
 (p['out_reports']/'full_cv_results.md').write_text('# CV完整性检查\n\n'+json.dumps(check,ensure_ascii=False,indent=2)+'\n\n只有全部方法/setting/折/三种子组合存在才可称为正式三种子结果。单次运行只验证当前种子的五折。',encoding='utf-8')
 print('CV_CHECK',check)
if __name__=='__main__':main()
