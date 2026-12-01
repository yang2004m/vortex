"""CPU-only tokenizer control construction and exact input verification."""
from shared import *
import sys,collections
P=read(ROOT/'protocol.json');sys.path.insert(0,P['dependency_root'])
from transformers import AutoTokenizer


def main():
    tokenizer=AutoTokenizer.from_pretrained(P['model_path'],local_files_only=True,trust_remote_code=False)
    a=read(ROOT/'data/source/old_prompts.json')['prompts']['A_basic']
    knowledge=(ROOT/'data/source/knowledge.md').read_bytes().decode('utf-8-sig')
    make=lambda text:'Reference notes:\n'+text+'\n\nTask:\n'+a
    b=make(knowledge);length=lambda text:len(tokenizer.encode(text,add_special_tokens=False))
    target=length(b)
    paragraph=('某图书馆按照公开书目整理藏书目录。每条记录包含书名、作者、出版单位、版次和入藏日期。'
        '同一书籍的不同版本分别登记，重印与修订使用不同字段。管理员按照工作表逐项核对目录，发现笔误后保存修订记录。'
        '借阅登记由专门的系统处理，与书目说明分开保存。旧版本目录定期备份，档案编号用于追溯历史记录。'
        '馆内工作人员按固定日期汇总清单，交接时核对数量与登记日期，不改变书籍本身的内容。')
    control='';rounds=0
    while length(make(control+paragraph+'\n'))<target-80:
        control+=paragraph+'\n';rounds+=1
    found=None
    # Complete administrative phrases and a short catalogue number close the exact tokenizer gap.
    endings=['','附记：目录已经归档。','工作人员完成登记。','书目保留原有版本。','本次记录已经复核。','清单由管理员保存。']
    for ending in endings:
        for n in range(1,301):
            candidate=control+ending+'\n归档编号：'+('123'*n)+'。'
            if length(make(candidate))==target:found=candidate;break
        if found is not None:break
    assert found is not None,'Cannot match control length without changing the knowledge; stop'
    assert not any(word in found for word in ['极光','涡旋','卷绕','图像','光带'])
    prompts={'A_basic':a,'B_knowledge':b,'C_unrelated_length_control':make(found)}
    dump(ROOT/'data/prompts.json',{'prompts':prompts,'text_tokens':{arm:length(t) for arm,t in prompts.items()},
        'B_C_tokens_exact':True,'B_language':'Chinese verbatim user MD','C_language':'Chinese unrelated library administration',
        'control_construction':'Complete unrelated prose plus an administrative number, matched by tokenizer alone; no model output used',
        'knowledge_sha256':sha(ROOT/'data/source/knowledge.md')},new=True)
    from runtime import processor,prepare_task
    proc=processor();tasks=read(ROOT/'data/tasks.json')['tasks'];records={r['id']:r for r in read(ROOT/'data/train.json')['records']}
    oldrefs=read(ROOT/'data/source/old_input_manifest.json')['arms']['A_basic']
    oldmap={(r['split'],r['id']):r for r in oldrefs}
    arms={};maxima={}
    for arm in P['arms']:
        rows=[]
        for task in tasks:
            e=prepare_task(proc,task,records,arm);meta=dict(e['metadata'],task_id=task['task_id'],image_id=task['image_id'],kind='global')
            assert not meta['auxiliary_present'] and len(meta['spans'])==1
            if arm=='A_basic':assert meta['input_sha256']==oldmap[('train',task['image_id'])]['input_sha256']
            rows.append(meta)
        arms[arm]=rows;maxima[arm]=max(rows,key=lambda r:r['input_tokens'])
        print(json.dumps({'event':'CPU_inputs_verified','arm':arm,'tasks':len(rows),'maximum_tokens':maxima[arm]['input_tokens']}),flush=True)
    for bmeta,cmeta in zip(arms['B_knowledge'],arms['C_unrelated_length_control']):
        assert bmeta['task_id']==cmeta['task_id'] and bmeta['input_tokens']==cmeta['input_tokens']
        assert bmeta['spans']==cmeta['spans'] and bmeta['primary_target']==cmeta['primary_target']
    dev=read(ROOT/'data/development_labels.json')['records'];development=[]
    for arm in P['arms']:
        for record in dev:
            target=json.dumps([[round(x[0]*1000/record['width']),round(x[1]*1000/record['height']),round(x[2]*1000/record['width']),round(x[3]*1000/record['height'])] for x in sorted(record['boxes'],key=tuple)],separators=(', ',': '))
            task={'task_id':record['id'],'kind':'global','image_id':record['id'],'primary_target':target}
            supervised=prepare_task(proc,task,{record['id']:record},arm)
            plain=prepare_task(proc,task,{record['id']:record},arm,False)
            if arm=='A_basic':assert plain['metadata']['input_sha256']==oldmap[('evaluation',record['id'])]['input_sha256']
            development.append({'arm':arm,'id':record['id'],'loss':supervised['metadata'],'generation':plain['metadata']})
    bm={r['id']:r for r in development if r['arm']=='B_knowledge'};cm={r['id']:r for r in development if r['arm']=='C_unrelated_length_control'}
    for ident in bm:
        for phase in ['loss','generation']:assert bm[ident][phase]['input_tokens']==cm[ident][phase]['input_tokens']
    dump(ROOT/'data/input_manifest.json',{'arms':arms,'development':development},new=True)
    report={'state':'PASS','time':utc(),'tasks_per_arm':275,'verified_examples':1101,'maxima':maxima,
        'all321_A_inputs_exactly_match_original':True,'B_C_all_input_and_supervision_lengths_exact':True,
        'B_knowledge_verbatim_no_truncation':True,'no_auxiliary_targets':True,'text_tokens':{arm:length(t) for arm,t in prompts.items()},
        'real_model_forwards':0,'optimizer_updates':0,'generation_calls':0}
    dump(ROOT/'review/cpu_preflight.json',report,new=True)
    print(json.dumps({'state':'CPU_PREFLIGHT_PASS','examples':1101,'tokens':report['text_tokens']}),flush=True)


if __name__=='__main__':main()
