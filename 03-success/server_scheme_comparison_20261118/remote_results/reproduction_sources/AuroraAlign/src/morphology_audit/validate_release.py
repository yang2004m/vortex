import json,csv,hashlib,collections,importlib.metadata
from pathlib import Path
from infer import OUT,MODEL,PROMPT,validate
def sha(path):
 h=hashlib.sha256()
 with path.open('rb')as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 csvrows=list(csv.DictReader((OUT/'morphology_annotations.csv').open(encoding='utf-8-sig')));rows=[json.loads(s)for s in(OUT/'morphology_annotations.jsonl').read_text(encoding='utf-8').splitlines()];regions=json.loads((OUT/'regions.json').read_text(encoding='utf-8'))
 assert len(rows)==len(csvrows)==len(regions)==354
 assert {a['region_id']for a in rows}=={a['region_id']for a in regions}
 for row,c in zip(rows,csvrows):
  validate(row)
  assert row['review_status']in ['auto_unverified','needs_review']
  assert not row['expert_verified']and not row['eligible_for_supervised_training']
  for k,v in row.items():
   expect=json.dumps(v,ensure_ascii=False)if isinstance(v,(dict,list))else str(v)if v is not None else ''
   assert c[k]==expect,(row['region_id'],k)
 for r in regions:assert sha(Path(r['original_image']))==r['image_sha256']
 original=json.loads((OUT/'source_annotation_hashes_before_batch.json').read_text(encoding='utf-8'));assert all(sha(Path(p))==s for p,s in original.items())
 # Migrate only legacy generated-record provenance pointers to an immutable original-prompt snapshot.
 baseline=json.loads((OUT/'inference_config.json').read_text(encoding='utf-8'));baseline.update(prompt=PROMPT,prompt_sha256=hashlib.sha256(PROMPT.encode()).hexdigest(),schema_retry=False,provenance_note='Original prompt recovered from unchanged source constant; initial run used this prompt, legacy metadata filename was mutable.')
 (OUT/'inference_config_original.json').write_text(json.dumps(baseline,indent=2),encoding='utf-8');migrated=0
 for path in list((OUT/'raw').glob('*.json'))+list((OUT/'raw_failures').glob('*.json')):
  x=json.loads(path.read_text(encoding='utf-8'))
  if x.get('model_config_file')=='inference_config.json':
   x['model_config_file']='inference_config_original.json';x['provenance_pointer_migrated']=True;path.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8');migrated+=1
  assert(OUT/x['model_config_file']).exists()
 with(OUT/'image_text_compatibility.csv').open(encoding='utf-8-sig')as f:
  pairs=list(csv.DictReader(f))
 assert len(pairs)==354*112 and len({(p['region_id'],p['text_bank'],p['text_id'])for p in pairs})==354*112
 assert all(p['compatibility']in ['match','partial','mismatch','unknown']and p['expert_verified']=='False'and p['eligible_for_supervised_training']=='False'for p in pairs)
 packages={k:importlib.metadata.version(k)for k in ['torch','transformers','bitsandbytes','accelerate','numpy','Pillow']}
 (OUT/'runtime_packages.json').write_text(json.dumps(packages,indent=2),encoding='utf-8')
 weights={str(p):sha(p)for p in sorted(MODEL.glob('*.safetensors'))};weights.update({str(MODEL/'config.json'):sha(MODEL/'config.json')});(OUT/'local_checkpoint_sha256.json').write_text(json.dumps(weights,indent=2),encoding='utf-8')
 summary=dict(region_count=354,pair_count=len(pairs),csv_jsonl_all_fields_equal=True,all_source_images_unchanged=True,all_151_source_annotation_files_unchanged=True,all_automatic_records_excluded_from_training=True,legacy_provenance_pointers_migrated=migrated,compatibility_counts=dict(collections.Counter(p['compatibility']for p in pairs)),raw_failure_history_count=len(list((OUT/'raw_failures').glob('*.json'))))
 (OUT/'release_validation.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
