"""New A/B/C study: source labels/order unchanged, replace domain text only. CPU preparation."""
from pathlib import Path
import hashlib,json,shutil,datetime,sys,collections
WORK=Path(__file__).resolve().parent
ROOT=WORK/'MD知识替换三组1200步对照_20261026'
OLD=Path('D:/classification/领域文本三组2400步对照_20261025')
LONG=Path('D:/classification/领域文本长程预算对照_20261024')
BASE=WORK/'云端移植包_知识流程对照_20261026/aurora_cloud'
DOC=Path('C:/Users/DeepLearningGroup/Desktop/涡旋极光的形状特点.md')
PROD=Path('D:/classification/MD知识替换三组1200步对照_20261026')
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
    return h.hexdigest()
def dump(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2)
def main():
    assert not ROOT.exists(),'Never overwrite an existing study'
    assert sha(DOC)=='6c38a7ef0d47d5c87cbcd63d50f725ea988d2d03a7e97bf921003dd18c258de4'
    for folder in ['code','data/images','data/source','review','web','logs','results','cache/hf','cache/torch','tmp']:(ROOT/folder).mkdir(parents=True)
    for name in ['shared.py','formats.py','runtime.py','run.py','audit.py','supervise.py','view_server.py']:
        shutil.copyfile(BASE/'code'/name,ROOT/'code'/name)
    for name in ['index.html','app.js','style.css']:shutil.copyfile(BASE/'web'/name,ROOT/'web'/name)
    train=read(OLD/'data/train.json')['records'];dev=read(OLD/'data/eval_labels.json')['records']
    assert len(train)==275 and len(dev)==46
    for r in train+dev:
        path=Path(r['path']);assert sha(path)==r['sha256'];destination=ROOT/'data/images'/(r['id']+'.jpg')
        shutil.copyfile(path,destination);r['path']=destination.relative_to(ROOT).as_posix()
    assert not {d for r in train for d in r['dates']} & {d for r in dev for d in r['dates']}
    dump(ROOT/'data/train.json',{'records':train});dump(ROOT/'data/development_labels.json',{'records':dev})
    dump(ROOT/'data/development_inputs.json',{'records':[{k:v for k,v in r.items() if k!='boxes'} for r in dev]})
    tasks=[]
    for r in train:
        target=json.dumps([[int(round(b[0]*1000/r['width'])),int(round(b[1]*1000/r['height'])),int(round(b[2]*1000/r['width'])),int(round(b[3]*1000/r['height']))] for b in sorted(r['boxes'],key=tuple)],separators=(', ',': '))
        tasks.append({'task_id':r['id'],'kind':'global','image_id':r['id'],'primary_target':target,
            'aux_by_arm':{a:'' for a in ['A_basic','B_knowledge','C_unrelated_length_control']}})
    dump(ROOT/'data/tasks.json',{'tasks':tasks})
    oldorder=read(LONG/'data/order.json')['ids_by_update'];assert len(oldorder)==1200
    dump(ROOT/'data/order.json',{'updates':[{'step':i+1,'tasks':ids} for i,ids in enumerate(oldorder)],
        'source':'Exact original1200 paired ids_by_update, all three arms','source_sha256':sha(LONG/'data/order.json')})
    for file,target in [(DOC,'knowledge.md'),(OLD/'data/prompts.json','old_prompts.json'),(OLD/'data/input_manifest.json','old_input_manifest.json'),
        (OLD/'protocol.json','old_protocol.json'),(LONG/'binding.json','old_long_binding.json'),
        (Path('D:/classification/教师接口试测_20261023/asset_manifest.json'),'model_asset_manifest.json')]:
        shutil.copyfile(file,ROOT/'data/source'/target)
    shutil.copyfile(LONG/'data/runtime_bias_contract.json',ROOT/'data/runtime_bias_contract.json')
    shutil.copyfile(OLD/'review/pilot_visual_cases.json',ROOT/'review/pilot_visual_cases.json')
    p=read(BASE/'protocol.template.json');oldp=read(OLD/'protocol.json')
    for key in ['model_id','revision','model_path','runtime_python','input','adapter']:p[key]=oldp[key]
    p.update(experiment='Original A/B/C1200 comparison with user MD replacement knowledge',production_root=str(PROD),
        dependency_root=str(LONG/'deps'),arms=['A_basic','B_knowledge','C_unrelated_length_control'],
        authorization='Human confirmed old A/B/C,1200 each, then explicitly requested local PC execution on2026-10-26.',
        knowledge_sha256=sha(DOC),knowledge_verbatim_every_B_input=True,source_labels='Original321 dataset, not new29 reannotations',
        no_rationale_supervision=True)
    for key in ['shared_template','position_interpretation','knowledge_verbatim_every_input','prior_windows_preflight','cloud_preflight_scope','portability']:p.pop(key,None)
    p['training'].update(auxiliary_loss_weight=0.,loss='Original answer-only mean token CE, image/task mean then batch mean',
        causal_layout='Single assistant JSON coordinate answer; no process or reason target',task_mix=[4,0],
        interpretation='Knowledge conditioning during training and inference; not evidence of internal knowledge understanding')
    p['evaluation'].update(stages=[1200],common_untrained_baseline=138,trained_global_generations=138,
        whole_image_generations=276,loss_forwards=276,region_teacher_forced_diagnostic_forwards=0,
        primary_output='Original greedy160token/EOS with90s wall stop; no first-JSON early stop, no repair or reask',
        role='Same46 previously used development images, no blind-test claim',
        baseline='Same initial adapter evaluated once per text condition,138 calls total; no single-prompt baseline shared across conditions')
    p['evaluation'].pop('region_diagnostic',None)
    p['budget'].update(generation_calls_max=276,wall_seconds_max=86400)
    p['counts']={'source_train_images':275,'development_images':46,'human_reannotated_images_used':0,
        'global_tasks':275,'region_tasks':0,'unique_images_in_actual_tasks':275,
        'total_reference_boxes':sum(len(r['boxes']) for r in train+dev)}
    p['comparison_boundary']='New B uses longer Chinese knowledge than old English B. New C matches Chinese/token length; old B results are historical references, not a controlled measure of text quality alone.'
    dump(ROOT/'protocol.json',p)
    dump(ROOT/'review/data_preparation.json',{'state':'PASS','time':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'all321_image_SHA_verified':True,'all_original_coordinates_unchanged':True,'paired_order_exact':True,'new29_annotations_used':False,
        'knowledge_bytes_exact':True,'real_updates':0,'model_forwards':0,'generation_calls':0,'counts':p['counts']})
    print(json.dumps({'state':'ABC_DATA_PREPARED','root':str(ROOT),'source_images':321,'real_updates':0},ensure_ascii=True))
if __name__=='__main__':main()
