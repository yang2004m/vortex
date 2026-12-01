"""Adapt copied orchestration to a global-only A/B/C comparison; no model execution."""
from pathlib import Path
ROOT=Path(__file__).resolve().parent/'MD知识替换三组1200步对照_20261026'

def main():
    file=ROOT/'code/runtime.py';text=file.read_text(encoding='utf-8')
    a=text.index('COMMON =');b=text.index('\ndef seed_all',a)
    text=text[:a]+'''PROMPTS = read(ROOT/'data/prompts.json')['prompts']
ACTIVE_ARM = P['arms'][0]

def select_arm(arm):
    global ACTIVE_ARM
    assert arm in P['arms'] and arm in PROMPTS
    ACTIVE_ARM = arm
    return hashlib.sha256(PROMPTS[arm].encode()).hexdigest()

'''+text[b:]
    a=text.index('def prepare_images(');b=text.index('\ndef optimizer(',a)
    text=text[:a]+'''def prepare_images(proc, images, kind, primary=None, auxiliary=''):
    assert kind=='global' and len(images)==1 and not auxiliary
    prompt=PROMPTS[ACTIVE_ARM]
    if ACTIVE_ARM=='B_knowledge':assert prompt.count(KNOWLEDGE)==1
    else:assert KNOWLEDGE not in prompt
    messages=[{'role':'user','content':[{'type':'image'},{'type':'text','text':prompt}]}]
    prefix=proc.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
    prefix_ids=proc(text=[prefix],images=images,return_tensors='pt')
    spans=[];inputs=prefix_ids
    if primary is not None:
        full=prefix+primary+'<|im_end|>\\n'
        inputs=proc(text=[full],images=images,return_tensors='pt')
        assert torch.equal(inputs['input_ids'][:,:prefix_ids['input_ids'].shape[1]],prefix_ids['input_ids'])
        spans=[{'kind':'primary','start':prefix_ids['input_ids'].shape[1],'end':inputs['input_ids'].shape[1],'weight':1.}]
        assert 1<spans[0]['end']-spans[0]['start']<=160
    length=inputs['input_ids'].shape[1];assert length<=P['training']['max_sequence_tokens']
    grid=inputs['image_grid_thw'].tolist();assert grid==[[1,28,28]]
    return {'inputs':inputs,'spans':spans,'metadata':{'input_sha256':state_sha(inputs),'input_tokens':length,
        'prefix_tokens':prefix_ids['input_ids'].shape[1],'main_end':length,'main_prefix_sha256':tensor_sha(inputs['input_ids']),
        'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),'knowledge_sha256':P['knowledge_sha256'] if ACTIVE_ARM=='B_knowledge' else None,
        'knowledge_included_once':ACTIVE_ARM=='B_knowledge','grid':grid,'spans':spans,'primary_target':primary,'auxiliary_present':False}}


def prepare_task(proc, task, records, arm, supervised=True):
    select_arm(arm)
    e=prepare_images(proc,input_images(task,records),task['kind'],task['primary_target'] if supervised else None)
    e['task_id']=task['task_id']
    return e

'''+text[b:]
    file.write_text(text,encoding='utf-8')
    file=ROOT/'code/run.py';text=file.read_text(encoding='utf-8')
    a=text.index('class JsonOrTimeStop');b=text.index('\ndef main():',a)
    text=text[:a]+'''class WallStop(StoppingCriteria):
    def __init__(self):self.started=time.perf_counter();self.wall_hit=False
    def __call__(self,input_ids,scores,**kwargs):
        self.wall_hit=time.perf_counter()-self.started>=P['evaluation']['generation_max_seconds']
        return self.wall_hit


def global_example(proc,record,supervised,arm):
    task={'task_id':record['id'],'kind':'global','image_id':record['id'],'aux_by_arm':{arm:''}}
    if supervised:
        task['primary_target']=json.dumps([[round(b[0]*1000/record['width']),round(b[1]*1000/record['height']),
            round(b[2]*1000/record['width']),round(b[3]*1000/record['height'])] for b in sorted(record['boxes'],key=tuple)],separators=(', ',': '))
    return prepare_task(proc,task,{record['id']:record},arm,supervised)

'''+text[b:]
    text=text.replace("checkpoints=6,updates_completed", "checkpoints=3,updates_completed")
    text=text.replace("devmeta={r['id']:r for r in manifest['development']}","devmeta={(r['arm'],r['id']):r for r in manifest['development']}")
    text=text.replace("stages=[dict(pre['initial_record'],arm='BASE',step=0)]+sorted(selected,key=lambda r:(r['step'],r['arm']))",
        "stages=[dict(pre['initial_record'],arm=a,step=0) for a in P['arms']]+sorted(selected,key=lambda r:(r['step'],r['arm']))")
    text=text.replace('global_example(proc,record,True)','global_example(proc,record,True,arm)').replace('global_example(proc,record,False)','global_example(proc,record,False,arm)')
    text=text.replace("devmeta[record['id']]","devmeta[(arm,record['id'])]")
    text=text.replace('stop=JsonOrTimeStop(proc.tokenizer,prefix)','stop=WallStop()')
    text=text.replace("with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):","with torch.inference_mode():")
    text=text.replace("'json_stop':stop.json_complete,","'json_stop':False,")
    a=text.index('        if step in [0,1200]:');b=text.index("        terminal=",a);text=text[:a]+text[b:]
    text=text.replace('==322','==276').replace("==196","==0").replace('generations=322,development_loss_forwards=322','generations=276,development_loss_forwards=276').replace('training_region_loss_forwards=196','training_region_loss_forwards=0')
    file.write_text(text,encoding='utf-8')
    file=ROOT/'code/shared.py';text=file.read_text(encoding='utf-8').replace("for arm in ['K0', 'K1', 'K2']","for arm in ['A_basic','B_knowledge','C_unrelated_length_control']")
    file.write_text(text,encoding='utf-8')
    print('ABC_RUNTIME_ADAPTED_NO_MODEL_EXECUTION')

if __name__=='__main__':main()
