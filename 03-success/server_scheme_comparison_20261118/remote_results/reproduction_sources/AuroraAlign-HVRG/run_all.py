"""Versioned pipeline runner; existing files alone are never completion evidence."""
import argparse,hashlib,json,os,subprocess,sys
from pathlib import Path
for variable in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
 os.environ.setdefault(variable,'1')
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'src'))
from hvrg_utils.common import P,ensure_dirs
from hvrg_utils.protocol import PROTOCOL,digest
STEPS=[('phase0','phase0_audit.py','results/phase0/audit.json'),('phase1','phase1_candidate_coverage.py','results/phase1/selection.json'),('global','phase2_generate_global.py','data/global_captions/completion.json'),('patch','phase3_generate_patch.py','data/patch_captions/completion.json'),('quality','phase4_caption_quality.py','results/phase4/summary.json'),('embed','phase5_embed_captions.py','data/caption_embeddings/meta.json'),('alignment','phase5_embedding_alignment.py','results/phase5/summary.json'),('rerank','phase6_frozen_reranking.py','results/phase6/gate_admission.json'),('gate','phase7_reliability_fusion.py','results/phase7/summary.json'),('cv','phase8_full_cv.py','results/phase8/full_cv_check.json'),('reports','write_reports.py','reports/FINAL_RESEARCH_CONCLUSIONS_中文.md')]

def run_root():return P()['out_results'].parent

def fingerprint(index):
 files=list((ROOT/'src').rglob('*.py'))+list((ROOT/'configs').glob('*.yaml'))+[ROOT/'experiments'/STEPS[index][1],Path(__file__)]
 values={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
 if index:
  previous=run_root()/'state'/f'{STEPS[index-1][0]}.json'
  values['upstream']=hashlib.sha256(previous.read_bytes()).hexdigest() if previous.exists() else 'missing'
 return digest(dict(protocol=PROTOCOL,files=values,seed=os.environ.get('HVRG_SEED','0')))

def done(index):
 step=STEPS[index];state=run_root()/'state'/f'{step[0]}.json';output=run_root()/step[2]
 if not state.exists() or not output.exists():return False
 record=json.loads(state.read_text())
 return record.get('fingerprint')==fingerprint(index) and record.get('outputs')==output_hashes(index)

def output_hashes(index):
 name,_,relative=STEPS[index];run=run_root();main=run/relative
 locations=[main.parent]
 if name=='phase1':locations.append(P()['out_proposals'])
 if name=='reports':locations=[main]
 files=[]
 for path in locations:
  files.extend([path] if path.is_file() else [f for f in path.glob('*') if f.is_file()])
 return {str(f.relative_to(run)):hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(set(files))}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--list',action='store_true');ap.add_argument('--only',nargs='+',choices=[x[0] for x in STEPS]);ap.add_argument('--from',dest='start',choices=[x[0] for x in STEPS]);ap.add_argument('--force',action='store_true');ap.add_argument('--seed',type=int,choices=[0,1,2]);ap.add_argument('--run-dir',type=Path)
 args=ap.parse_args()
 if args.only and args.start:ap.error('--only and --from are mutually exclusive')
 if args.run_dir:os.environ['HVRG_RUN_DIR']=str(args.run_dir.resolve())
 if args.seed is not None:
  os.environ['HVRG_SEED']=str(args.seed)
  if args.run_dir is None:os.environ['HVRG_RUN_DIR']=str(ROOT/'runs'/f'corrected_v2_seed{args.seed}')
 if args.list:
  for i,step in enumerate(STEPS):print(step[0],step[1],'done='+str(done(i)))
  print('run directory:',run_root());return
 ensure_dirs();start=[x[0] for x in STEPS].index(args.start) if args.start else 0
 for i,step in enumerate(STEPS):
  name,script,relative=step
  if i<start or (args.only and name not in args.only):continue
  if done(i) and not args.force:print('skip',name);continue
  if i and not done(i-1):raise SystemExit(f'{name}: upstream {STEPS[i-1][0]} missing/stale. Run dependencies first.')
  subprocess.run([sys.executable,str(ROOT/'experiments'/script)],cwd=ROOT,check=True)
  output=run_root()/relative
  if not output.exists():raise SystemExit('Stage did not produce '+str(output))
  if name in ['global','patch'] and not json.loads(output.read_text()).get('complete'):raise SystemExit(name+': generation is incomplete or schema-invalid; downstream stages refused')
  state=run_root()/'state'/f'{name}.json';state.parent.mkdir(parents=True,exist_ok=True)
  state.write_text(json.dumps(dict(protocol=PROTOCOL,fingerprint=fingerprint(i),outputs=output_hashes(i)),indent=2))
 print('REQUESTED_STEPS_OK')
if __name__=='__main__':main()
