import json,csv,hashlib,zipfile,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'results/morphology_audit_20261113'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb')as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 result=json.loads((OUT/'release_validation.json').read_text(encoding='utf-8'));assert result['region_count']==354 and result['pair_count']==39648
 dest=OUT/'input_text_banks';dest.mkdir(exist_ok=True)
 for src,name in [(Path('/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/aurora_morphology_kb/aurora_embedding_texts.csv'),'v01_texts.csv'),(Path('/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/aurora_vortex_grounding_kb_v0.2/embedding_visual_descriptions.csv'),'v02_visual_texts.csv')]:shutil.copyfile(src,dest/name)
 schema={'$schema':'https://json-schema.org/draft/2020-12/schema','title':'Auto-unverified ASI morphology annotation','type':'object','required':['region_id','morphology_labels','winding_evidence','arc_continuity','contrast','context_needed','visual_evidence','confidence','review_status','features','expert_verified','eligible_for_supervised_training'],'properties':{'region_id':{'type':'string'},'morphology_labels':{'type':'array','minItems':1,'uniqueItems':True,'items':{'enum':['spiral','curl','hook','bend','fold','crossing','diffuse','uncertain']}},'winding_evidence':{'enum':['clear','partial','absent','uncertain']},'arc_continuity':{'enum':['continuous','fragmented','uncertain']},'contrast':{'enum':['high','medium','low']},'context_needed':{'type':'boolean'},'visual_evidence':{'type':'string'},'confidence':{'type':'number','minimum':0,'maximum':1},'review_status':{'enum':['auto_unverified','needs_review']},'expert_verified':{'const':False},'eligible_for_supervised_training':{'const':False},'features':{'type':'object','additionalProperties':{'enum':['yes','no','unknown']}}}}
 (OUT/'annotation_schema.json').write_text(json.dumps(schema,indent=2),encoding='utf-8')
 shutil.copyfile(ROOT/'src/morphology_audit/README.md',OUT/'README.md')
 code=OUT/'reproducible_code';code.mkdir(exist_ok=True)
 for p in(ROOT/'src/morphology_audit').glob('*.py'):shutil.copyfile(p,code/p.name)
 shutil.copyfile(ROOT/'tests/test_morphology_audit.py',code/'test_morphology_audit.py');shutil.copyfile(ROOT/'requirements_morphology_audit.txt',code/'requirements_morphology_audit.txt')
 files=[p for p in sorted(OUT.rglob('*'))if p.is_file()and p.name!='manifest_sha256.csv']
 with(OUT/'manifest_sha256.csv').open('w',encoding='utf-8-sig',newline='')as f:
  w=csv.writer(f);w.writerow(['relative_path','sha256']);[w.writerow([str(p.relative_to(OUT)),sha(p)])for p in files]
 archive=OUT.with_suffix('.zip')
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED)as z:
  for p in sorted(OUT.rglob('*')):
   if p.is_file():z.write(p,Path(OUT.name)/p.relative_to(OUT))
 print('Release archive:',archive,'bytes:',archive.stat().st_size,flush=True)
if __name__=='__main__':main()
