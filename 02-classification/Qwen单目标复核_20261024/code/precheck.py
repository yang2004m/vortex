from runtime import *
from metrics import tests
import importlib.util,importlib.metadata

def main():
 assert not (ROOT/'binding.json').exists();cases=read(ROOT/'data/gt_cases.json')['records'];infer=read(ROOT/'data/infer_cases.json')['records'];assert len(cases)==len(infer)==46 and all(len(x['boxes'])==1 for x in cases) and all('boxes' not in x for x in infer)
 from transformers import AutoProcessor
 proc=AutoProcessor.from_pretrained(P['model_path'],min_pixels=P['input']['min_pixels'],max_pixels=P['input']['max_pixels'],local_files_only=True,trust_remote_code=False);ip=proc.image_processor;ip.min_pixels=P['input']['min_pixels'];ip.max_pixels=P['input']['max_pixels'];ip.size={'shortest_edge':ip.min_pixels,'longest_edge':ip.max_pixels}
 refs={r['id']:r for r in read(ROOT/'data/reference_raw_legacy.json')['records']+read(ROOT/'data/reference_new_inputs.json')['records']};rows=[]
 for r in infer:
  e=prepare_record(proc,r,False);assert e['input_sha256']==refs[r['id']]['input_sha256'] and e['target'] is None and e['answer_len'] is None;rows.append({'id':r['id'],'split':r['split'],'source_fold':r['source_fold'],'image_sha256':r['sha256'],'input_sha256':e['input_sha256'],'grid':e['grid']})
 dump(ROOT/'data/cpu_input_manifest.json',{'records':rows})
 names=None;shapes=None
 for f in P['source_finals']:
  assert sha(f['path'])==f['file_sha256'];ck=torch.load(f['path'],map_location='cpu',weights_only=False);assert ck['step']==60 and ck['fold']==f['fold'] and state_sha(ck['adapter'])==f['adapter_state_sha256'];assert len(ck['adapter'])==144
  sig={k:(tuple(v.shape),str(v.dtype)) for k,v in ck['adapter'].items()}
  if shapes is None:shapes=sig
  else:assert sig==shapes
  del ck
 source=verify_source_files();runtime_files=[Path(sys.executable)];versions={}
 for pkg in ['torch','transformers','bitsandbytes','peft','accelerate','numpy','PIL']:
  spec=importlib.util.find_spec(pkg)
  if spec and spec.origin:runtime_files.append(Path(spec.origin))
  try:versions[pkg]=importlib.metadata.version('Pillow' if pkg=='PIL' else pkg)
  except importlib.metadata.PackageNotFoundError:versions[pkg]='signed local deps'
 dump(ROOT/'review/precheck.json',{'state':'precheck_pass','actual_optimizer_updates':0,'actual_generations':0,'all46_GT_free_inputs_equal_signed_references':True,'all3_original_adapter144_keys_and_state_SHA_pass':True,'model_assets':source,'metric_tests':tests(),'runtime_versions':versions,'time':utc()})
 local=list((ROOT/'code').glob('*.py'))+list((ROOT/'data').rglob('*'))+list((ROOT/'deps').rglob('*'))+[ROOT/'protocol.json',ROOT/'实验说明.md',ROOT/'prepare.py',ROOT/'implement.py',ROOT/'review/source_reuse.json',ROOT/'review/precheck.json'];external=[Path(x['path']) for x in infer]+[Path(f['path']) for f in P['source_finals']]+runtime_files+[Path(P['source_smoke_root'])/'asset_manifest.json'];assets=read(Path(P['source_smoke_root'])/'asset_manifest.json');asset_entries={str((Path(P['model_path'])/x['name']).resolve()):x for x in assets['entries']};files=[]
 for p in sorted(set(x.resolve() for x in local+external if x.is_file()),key=str):files.append({'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p),'scope':'local' if p.is_relative_to(ROOT) else 'external_read_only'})
 for name,e in asset_entries.items():files.append({'path':name,'bytes':e['bytes'],'sha256':e['sha256'],'scope':'external_read_only_model_already_fully_verified'})
 dump(ROOT/'binding.json',{'state':'frozen_before_46_generations','files':files,'optimizer_updates_max':0,'generation_calls_max':46,'created_utc':utc()});assert verify_binding()==sha(ROOT/'binding.json');dump(ROOT/'review/work_status.json',{'state':'precheck_and_binding_PASS_launch_pending','actual_updates':0,'actual_generations':0,'binding_sha256':sha(ROOT/'binding.json')});print(json.dumps({'event':'precheck_and_binding_pass','files':len(files),'cases':46,'optimizer_updates':0,'binding_sha256':sha(ROOT/'binding.json')}),flush=True)
if __name__=='__main__':main()
