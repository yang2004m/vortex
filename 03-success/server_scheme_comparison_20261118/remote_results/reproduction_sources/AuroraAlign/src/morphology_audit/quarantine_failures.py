"""Explicit abstention records for invalid VLM output; never invent visual evidence."""
import json,time,shutil
from pathlib import Path
from infer import OUT,FEATURES,validate
def main():
 quarantined=[];(OUT/'raw_failures').mkdir(exist_ok=True)
 for path in(OUT/'raw').glob('*_0.json'):
  r=json.loads(path.read_text(encoding='utf-8'));a=r['annotation']
  echo=a is not None and len(a['morphology_labels'])>4
  if a is not None and not echo:continue
  backup=OUT/'raw_failures'/f'{path.stem}_quarantined_{time.time_ns()}.json';shutil.copyfile(path,backup)
  try:observed=json.loads(r['raw_response'])
  except Exception:observed={}
  # Retain raw evidence verbatim and all existing raw responses. The ONLY categorical interpretation is abstention.
  evidence=observed.get('visual_evidence')or'No schema-valid visual description was produced by the model.'
  fallback=dict(morphology_labels=['uncertain'],winding_evidence='uncertain',arc_continuity=observed.get('arc_continuity')if observed.get('arc_continuity')in ['continuous','fragmented','uncertain']else'uncertain',contrast=observed.get('contrast')if observed.get('contrast')in ['high','medium','low']else'low',context_needed=observed.get('context_needed')if type(observed.get('context_needed'))is bool else True,visual_evidence=evidence,confidence=observed.get('confidence')if type(observed.get('confidence'))in [int,float]and 0<=observed['confidence']<=1 else 0,features={k:'unknown'for k in FEATURES})
  validate(fallback);r.update(annotation=fallback,schema_fallback=True,fallback_reason='Unresolved malformed categorical response or full-enum echo; exported uncertainty is pipeline abstention, not model-confirmed morphology.',original_error=r.get('error',''),error='',quarantined_response=str(backup.relative_to(OUT)),model_confidence_not_usable=True)
  path.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf-8');quarantined.append(dict(region_id=r['region_id'],reason=r['fallback_reason'],source_raw_record=str(backup.relative_to(OUT))))
 (OUT/'quarantined_regions.json').write_text(json.dumps(quarantined,indent=2),encoding='utf-8');print('Explicit pipeline Unknown abstentions:',len(quarantined),'(not successful VLM classifications)',flush=True)
if __name__=='__main__':main()
