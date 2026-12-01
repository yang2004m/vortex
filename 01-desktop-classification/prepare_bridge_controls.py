"""Prepare a separate, CPU-only study; never launches GPU work."""
from pathlib import Path
import json, hashlib, shutil, datetime

HERE=Path(__file__).resolve().parent
DEST=HERE/'qwen_bridge_controls_20261026'
SOURCE=Path('D:/classification/MD知识单组B1200步实验_20261026')

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def write(p,d):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False)

assert not DEST.exists(), 'New preparation root only; never overwrite/restart'
assert sha(SOURCE/'binding.json')=='eb655bf774edc778bccb50d8572513f2e54a78b9683b67101b73c43bfa6659b5'
assert sha(SOURCE/'protocol.json')=='631159589a9d10c5cc2bdef13b505a72035708bf7072bd78aaee9189f91f490a'
for folder in ['code','review/upstream','review/preflight','results','logs','tmp','cache','web']:(DEST/folder).mkdir(parents=True)
for name in ['protocol.json','binding.json','code/runtime.py','code/run.py','code/shared.py','code/audit.py','code/formats.py','review/preflight_reuse.json']:
    target=DEST/'review/upstream'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(SOURCE/name,target)
for name in ['runtime.py','formats.py']:
    shutil.copy2(SOURCE/'code'/name,DEST/'code'/name)
shutil.copytree(SOURCE/'data',DEST/'data')
source_pre=read(SOURCE/'review/preflight_reuse.json')
shutil.copy2(SOURCE/source_pre['initial_record']['path'],DEST/'review/source_initial.pt')
p=read(SOURCE/'protocol.json')
arms=['P1_merger','Pcap_language']
p.update(experiment='MD bridge-location and parameter-capacity controls',production_root=str(DEST),
    authorization='User requested preparatory code now, next GPU task only after current B finishes. Recommended initial scope: merger and parameter-matched language controls.',
    arms=arms,source_root=str(SOURCE),source_binding_sha256=sha(SOURCE/'binding.json'),
    source_protocol_sha256=sha(SOURCE/'protocol.json'),source_initial_sha256=sha(DEST/'review/source_initial.pt'),
    source_initial_protocol_sha256=p['preflight_reuse']['protocol_sha256'],
    execution_scope='Parameter-location controls only; evidence training waits for confirmed annotations.',
    adapter_specs={
      'P1_merger':{'tensors':160,'elements':3424256,'rank':8,'alpha':16,'merger':True},
      'Pcap_language':{'tensors':144,'elements':3424256,'rank':9,'alpha':18,'rank10_q_layers':list(range(20,36)),'merger':False}},
    added_adapter_initialization_seed=20261026)
p['budget']={'real_optimizer_unique_updates':2400,'actual_update_starts_max':2560,'synthetic_optimizer_updates_max':6,
 'AMP_skips_max':24,'preflight_real_forwards':0,'synthetic_generation_calls_max':0,'generation_calls_max':92,
 'wall_seconds_max':43200,'new_disk_GiB':2,'disk_free_floor_GiB':20,'automatic_resume':False,'automatic_extension':False,
 'anchor':'New study preflight start, only after prior B durable completion; never reset after failure'}
p['evaluation'].update(whole_image_generations=92,common_untrained_baseline=0,trained_global_generations=92,loss_forwards=92,
    inherited_comparisons='Reuse signed parent initial+MD and parent B1200 92 answers/CE only after their integrity/technical delivery. Never regenerate.',
    baseline='Parent B and initial state are inherited reference conditions, not newly trained arms.')
p['training']['AMP']['max_skips_entire_study']=24
for key in ['preflight_reuse','cancelled_ABC_history']:p.pop(key)
write(DEST/'protocol.json',p)
prompts=read(SOURCE/'data/prompts.json');prompt=prompts['prompts']['B_knowledge']
write(DEST/'data/prompts_new.json',{'prompts':{a:prompt for a in arms},'source_prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest()})
(DEST/'data/prompts.json').rename(DEST/'review/upstream/prompts_original.json')
(DEST/'data/prompts_new.json').rename(DEST/'data/prompts.json')
refs=read(SOURCE/'data/input_manifest.json')
refs={'arms':{a:refs['arms']['B_knowledge'] for a in arms},'development':[{**r,'arm':a} for a in arms for r in refs['development']]}
target=DEST/'data/input_manifest.json';target.rename(DEST/'review/upstream/input_manifest_original.json');write(target,refs)
write(DEST/'review/preparation.json',{'state':'CPU_PREPARATION_IN_PROGRESS','time':datetime.datetime.now(datetime.timezone.utc).isoformat(),
 'new_GPU_forwards':0,'new_optimizer_updates':0,'new_generations':0,'parent_modified':False,'evidence_labels_pending':True})
print(json.dumps({'prepared_root':str(DEST),'real_GPU_work':False},ensure_ascii=False))
