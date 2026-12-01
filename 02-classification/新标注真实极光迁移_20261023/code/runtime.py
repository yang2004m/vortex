from common import *

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def verify_binding():
 p=ROOT/'binding.json';b=read(p)
 for e in b['files']:
  q=Path(e['path']);assert q.is_file() and q.stat().st_size==e['bytes'] and sha(q)==e['sha256'],str(q)
 return sha(p)

def source_state():
 f=P['source_adapter'];assert sha(f['path'])==f['file_sha256'];ck=torch.load(f['path'],map_location='cpu',weights_only=False);assert ck['fold']==0 and ck['step']==60 and state_sha(ck['adapter'])==f['adapter_state_sha256'];return ck['adapter']

def journal(path,row):
 with Path(path).open('a',encoding='utf-8') as f:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())

def all_train():return read(ROOT/'data/train_legacy26.json')['records']+read(ROOT/'data/labels_train.json')['records']

def cpu_inputs(proc):
 rows=[]
 for r in all_train():
  e=prepare_record(proc,r,True);assert json.loads(e['target'])==sorted(json.loads(target_text(r)));
  if not r['boxes']:assert e['target']=='[]' and r.get('human_confirmation') and r.get('full_image_review')
  rows.append({'id':r['id'],'group_id':r['group_id'],'image_sha256':r['sha256'],'input_sha256':e['input_sha256'],'target':e['target'],'answer_tokens':e['answer_len'],'gt_count':len(r['boxes']),'kind':'supervised_train'})
 for split in ['dev','test']:
  for r in read(ROOT/('data/infer_'+split+'.json'))['records']:
   assert 'boxes' not in r;e=prepare_record(proc,r,False);assert e['target'] is None and e['answer_len'] is None
   rows.append({'id':r['id'],'group_id':r['group_id'],'image_sha256':r['sha256'],'input_sha256':e['input_sha256'],'kind':'GT_free_'+split})
 return {'records':rows,'training_pool':48,'eval_GT_free':20,'no_real_optimizer_updates':True}
