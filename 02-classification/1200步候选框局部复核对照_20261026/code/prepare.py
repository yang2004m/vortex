from shared import *
import collections, importlib.util, shutil
from PIL import Image, ImageDraw

SOURCE = Path('D:/classification/领域文本长程预算对照_20261024')
EXPECTED = 'bab14f7c9b8f4a322e0212ed635c6a09eb11cb5924ac45d82226d3d9956dd20b'

PROMPT = '''Assess a candidate region using only the supplied photograph. This is not a request to confirm a previous answer.
Two views show the same photograph. View 1 is the full image. View 2 may repeat the full image or show an expanded local crop. The thin cyan rectangle marks the candidate in each view. Judge the photographic content inside that rectangle; use its surroundings only to trace connected contours. The rectangle itself is not evidence.
An auroral vortex-like structure can appear as a curled, folded, twisted, or winding distortion of an auroral band. Consider coherent visible contour organization rather than brightness alone. A perfect S, closed loop, or full circle is not required. A bright isolated fragment alone is insufficient evidence. Single-frame appearance cannot establish physical rotation, vorticity, lifetime, or current direction.
Use support when visible morphology provides sufficient positive evidence; reject only when the visible region clearly does not fit; use uncertain when resolution, visibility, context, or morphology is insufficient or ambiguous. Do not guess.
Return exactly one JSON object with keys decision and evidence. decision must be support, reject, or uncertain. evidence must describe the visible basis in at most 15 English words. Do not give coordinates, additional keys, or markdown.'''

def view(im, original_bounds, target, path):
    src = im.crop(tuple(original_bounds))
    scale = min(448/src.width, 448/src.height)
    size = [max(1, round(src.width*scale)), max(1, round(src.height*scale))]
    offset = [(448-size[0])//2, (448-size[1])//2]
    canvas = Image.new('RGB', (448,448), (0,0,0))
    canvas.paste(src.resize(tuple(size), Image.Resampling.BICUBIC), tuple(offset))
    sx, sy = size[0]/src.width, size[1]/src.height
    rect = [(target[0]-original_bounds[0])*sx+offset[0], (target[1]-original_bounds[1])*sy+offset[1],
            (target[2]-original_bounds[0])*sx+offset[0], (target[3]-original_bounds[1])*sy+offset[1]]
    ImageDraw.Draw(canvas).rectangle(rect, outline=(0,220,255), width=1)
    canvas.save(path, format='PNG')
    return {'path':str(path),'sha256':sha(path),'source_bounds':original_bounds,
            'render_size':size,'offset':offset,'target_display_xyxy':rect,'canvas':[448,448]}

def main():
    assert sha(SOURCE/'binding.json') == EXPECTED
    assert read(SOURCE/'review/numeric_audit.json')['state'] == 'PASS'
    assert read(SOURCE/'review/completion_receipt.json')['durable_supervisor_exit_code'] == 0
    for d in ['data/views','results/raw','review','logs','cache','tmp','web','deps']:
        (ROOT/d).mkdir(parents=True,exist_ok=True)
    assert not (ROOT/'protocol.json').exists(), 'Do not prepare over an existing study'
    p = read(SOURCE/'protocol.json')
    oldbind = read(SOURCE/'binding.json')
    source_entries=[]
    for e in oldbind['files']:
        q=Path(e['path']); q=q if q.is_absolute() else SOURCE/q
        assert q.stat().st_size==e['bytes'] and sha(q)==e['sha256'],str(q)
        source_entries.append(dict(e,path=str(q)))
    evals=read(SOURCE/'data/eval_inputs.json')['records']
    labels=read(SOURCE/'data/eval_labels.json')['records']
    assert len(evals)==len(labels)==46 and all('boxes' not in r for r in evals)
    assert {r['id']:r['sha256'] for r in evals}=={r['id']:r['sha256'] for r in labels}
    train=read(SOURCE/'data/train.json')['records']
    assert {d for r in train for d in r['dates']}.isdisjoint(d for r in evals for d in r['dates'])
    checkpoints=[z for z in read(SOURCE/'results/checkpoint_index.json')['records'] if z['step']==1200]
    assert len(checkpoints)==3 and {z['arm'] for z in checkpoints}==set(p['arms'])
    locked={z['file_sha256'] for z in read(SOURCE/'results/stages.lock.json')['stages']}
    for z in checkpoints:
        assert sha(z['path'])==z['file_sha256'] and z['file_sha256'] in locked
    inputs, candidates, tasks, outputs, additional = [], [], {}, [], []
    for arm in p['arms']:
        ck=next(c for c in checkpoints if c['arm']==arm)
        for r in sorted(evals,key=lambda x:x['id']):
            assert sha(r['path'])==r['sha256']
            rawpath=SOURCE/'results/predictions/step_1200'/arm/(r['id']+'.json')
            raw=read(rawpath)
            assert raw['image_sha256']==r['sha256'] and raw['checkpoint_file_sha256']==ck['file_sha256']
            parsed=parse_boxes(raw['raw_output'],r['width'],r['height'])
            outputs.append({'arm':arm,'id':r['id'],'boxes':parsed['boxes'],'source_path':str(rawpath),
                            'source_sha256':sha(rawpath),'raw':raw,'schema_ok':parsed['schema_ok']})
            additional.append(rawpath)
            im=Image.open(r['path']).convert('RGB')
            assert list(im.size)==[r['width'],r['height']]
            for k,box in enumerate(parsed['boxes']):
                cid=f'{arm}__{r["id"]}__{k:02d}'
                full=view(im,[0,0,r['width'],r['height']],box,ROOT/'data/views'/(cid+'_full.png'))
                local=view(im,crop_bounds(box,r['width'],r['height']),box,ROOT/'data/views'/(cid+'_local.png'))
                c={'candidate_id':cid,'arm':arm,'id':r['id'],'prediction_index':k,'box':box,'full':full,'local':local,'task_ids':{}}
                for condition in ['same_global','same_local','base_local']:
                    actor='base' if condition=='base_local' else arm
                    v2=full if condition=='same_global' else local
                    identity={'actor':actor,'condition':condition,'view_sha256':[full['sha256'],v2['sha256']],
                              'prompt_sha256':hashlib.sha256(PROMPT.encode()).hexdigest()}
                    tid=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:24]
                    if tid not in tasks:
                        tasks[tid]={'task_id':tid,**identity,'views':[full,v2],'candidate_ids':[]}
                    tasks[tid]['candidate_ids'].append(cid); c['task_ids'][condition]=tid
                candidates.append(c)
    for name in ['eval_inputs.json','eval_labels.json','runtime_bias_contract.json','prompts.json']:
        shutil.copyfile(SOURCE/'data'/name, ROOT/'data'/name)
    shutil.copyfile(SOURCE/'review/pilot_visual_cases.json',ROOT/'data/visual_cases.json')
    shutil.copyfile(SOURCE/'code/common.py',ROOT/'deps/source_common_readonly_snapshot.py')
    shutil.copyfile(SOURCE/'code/metrics.py',ROOT/'deps/source_metrics_readonly_snapshot.py')
    tasklist=sorted(tasks.values(),key=lambda x:(0 if x['actor']=='base' else 1,x['actor'],x['condition'],x['task_id']))
    put(ROOT/'data/baseline.json',{'records':outputs})
    put(ROOT/'data/candidates.json',{'records':candidates})
    put(ROOT/'data/tasks.json',{'records':tasklist})
    put(ROOT/'data/checkpoints.json',{'records':checkpoints})
    counts=dict(collections.Counter(c['arm'] for c in candidates))
    protocol={'date':'2026-10-26','authorization':'User approved testing cropped-region second verification at1200 and comparison with prior results; current clarification: first test without additional post-training.',
      'source_root':str(SOURCE),'source_binding_sha256':EXPECTED,'source_stage':1200,
      'runtime_python':p['runtime_python'],'model_path':p['model_path'],'model_id':p['model_id'],'revision':p['revision'],
      'peft_dependency_root':str(SOURCE/'deps'),'adapter':p['adapter'],'arms':p['arms'],
      'conditions':['baseline','same_global','same_local','base_local'],
      'primary_condition':'same_local','primary_policy':'reject_only','secondary_policy':'support_only_sensitivity',
      'interpretation':'Only exact reject removes a candidate; uncertain, invalid, timeout and token cap preserve it in the primary policy. No changes to coordinates or new candidates.',
      'verifier_prompt':PROMPT,'verifier_prompt_shared_across_all_arms_and_conditions':True,
      'input':{'views':2,'canvas_each':[448,448],'letterbox':'bicubic without enhancement; original-resolution information only','expanded_crop_factor':1.5,'marker':'thin cyan candidate outline in both views; never human GT','global_control':'repeat same marked full image twice; same text and vision-token budget as local condition','image_grid_thw_each':[1,28,28]},
      'generation':{'max_new_tokens':80,'max_seconds_each':60,'do_sample':False,'num_beams':1,'no_reasks':True,'fresh_conversation_each_call':True},
      'evaluation':{'images':46,'role':'previously consumed development set, not independent blind test','labels_incomplete_possible':True,'labels_not_given_to_verifier':True,'single':36,'multi':6,'negative':4,'iou':[.3,.5,.7],'strict_iou':True,'matching':'one-to-one global highest-IoU greedy; single/multi-any/all-target kept separate','reference':'Old annotation version retained; unmatched predictions are scoring FPs, not expert-verified false targets.'},
      'counts':{'cached_baseline_outputs':len(outputs),'candidate_boxes':len(candidates),'by_arm':counts,'unique_new_generation_tasks':len(tasklist),'candidate_decisions_with_cache_reuse':len(candidates)*3},
      'budget':{'new_optimizer_updates':0,'new_training_examples':0,'real_preflight_forwards':0,'synthetic_preflight_forwards':2,'preflight_generations':0,'new_generation_max':len(tasklist),'wall_seconds':10800,'new_bytes_max':2*2**30,'free_floor_bytes':20*2**30,'automatic_resume':False,'no_automatic_followup_training':True},
      'limitations':['Same-model verifier is not independent evidence. Base verifier shares the same pretrained backbone and is not an independent expert.','All verifier conditions receive identical morphology guidance, including A/C; baseline-to-verifier gain cannot be attributed solely to cropping. Same_global versus same_local isolates the changed view.','Possible missing GT makes true biological precision/recall unknown; no verifier answer becomes human truth.','Previously coordinate-tuned adapter may not follow classification output format; invalid output rates and retained boxes are reported.','Only candidate filtering, no localization rerun or threshold tuning; no score-derived AP claim.','No rotation or physical-vorticity inference from a single photograph.','Known46 development set and one fixed checkpoint per arm; no top-journal proof claim.']}
    put(ROOT/'protocol.json',protocol)
    inherited=source_entries+[{'path':str(SOURCE/'binding.json'),'bytes':(SOURCE/'binding.json').stat().st_size,'sha256':EXPECTED,'role':'source_binding'}]
    extras=[SOURCE/'results/stages.lock.json',SOURCE/'results/checkpoint_index.json',SOURCE/'review/completion_receipt.json',SOURCE/'review/numeric_audit.json']+additional+[Path(c['path']) for c in checkpoints]
    for q in extras:inherited.append({'path':str(q),'bytes':q.stat().st_size,'sha256':sha(q),'role':'signed_source_result'})
    put(ROOT/'data/inherited_binding.json',{'files':inherited})
    put(ROOT/'review/preparation.json',{'state':'PASS','time':utc(),'old_binding_items_verified':len(source_entries),'candidate_boxes':len(candidates),'new_tasks':len(tasklist),'by_actor':dict(collections.Counter(t['actor'] for t in tasklist)),'human_labels_modified':0,'new_updates':0,'new_generations':0})
    print(json.dumps(protocol['counts']),flush=True)

if __name__=='__main__':main()
