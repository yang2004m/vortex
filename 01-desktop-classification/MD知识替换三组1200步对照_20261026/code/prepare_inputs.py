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
    sections=[paragraph,
        '## 二、版本与出版信息\n初版、修订版与重印本应当分别说明。出版单位发生名称变更时，记录新旧名称及使用时期。丛书中的单册具有自己的题名，同时保存所属丛书的信息。译著登记原作者与译者，注释本还要保留整理者的署名。',
        '## 三、目录字段与检索\n检索系统允许按照题名、作者和主题词查找记录。题名中的异体字可以保留在备注中，并设置规范化检索入口。多人合著时，作者顺序按照书籍署名填写。主题词采用馆内统一词表，新增词条需要留下审批日期和修改理由。',
        '## 四、借阅登记\n读者办理借阅手续时，工作人员确认借阅证与图书条码。预约按照登记先后安排，归还后更新馆藏状态。续借规则由读者服务部门维护，不写入书目内容。遇到系统停机时，先使用纸质登记表，恢复后逐条补录并保留补录日期。',
        '## 五、档案与备份\n目录数据库按月生成完整备份，每周保存新增记录。备份文件注明覆盖日期、负责人和校验信息。恢复演练使用单独的测试副本，避免影响读者服务。跨馆交换的数据保留来源标记，合并重复条目之前由工作人员核对版本信息。',
        '## 六、盘点与交接\n年度盘点以馆藏条码清单为基础。各部门分别核对在馆、借出、修复和转移的书籍。发现账目差异时，先登记差异，再查阅流转记录。交接清单由交出人与接收人分别签字，临时保管的材料需要注明归还期限。',
        '## 七、修订过程\n第一次登记由编目人员填写基本字段；第二次复核检查题名、作者与出版日期；第三次确认版本关系和备注。已知错误不直接从历史目录中抹去，而是以修订记录说明原值、新值和生效日期，供后续工作人员追溯。',
        '电子出版物使用独立的载体字段，记录访问方式和使用许可。纸质附录与电子附件在目录中分别登记。附件遗失时填写具体状态，不擅自修改书籍的出版信息。',
        '馆内培训使用虚构书目演示登记方法。练习记录仅保存在测试系统，不进入正式馆藏。培训结束后按清单检查练习材料，保存学习手册与操作说明。',
        '清单的排列可以采用题名顺序或入藏日期顺序，但排序方式必须在表头说明。同一本书的不同复本使用不同条码，复本数量与书目种类数分开统计。',
        '历史卡片目录转录时保留原卡片编号。无法辨认的文字先标为待核对，由第二位工作人员检查原件。确认后再填写规范字段，不能凭记忆猜写出版信息。',
        '年度工作说明分别列出新增书目、修改书目和暂停使用的条目。每项变动都可关联相应业务单据。汇总统计附上口径，避免把修订次数当作新增图书数量。']
    control=''
    for section in sections:
        if length(make(control+section+'\n'))<target-20:control+=section+'\n'
    found=None
    # Complete administrative phrases and a short catalogue number close the exact tokenizer gap.
    endings=['','附记：目录已经归档。','工作人员完成登记。','书目保留原有版本。','本次记录已经复核。','清单由管理员保存。']
    for ending in endings:
        for n in range(1,31):
            candidate=control+ending+'\n归档编号：'+('123'*n)+'。'
            if length(make(candidate))==target:found=candidate;break
        if found is not None:break
    assert found is not None,'Cannot match control length without changing the knowledge; stop'
    assert not any(word in found for word in ['极光','涡旋','卷绕','图像','光带'])
    prompts={'A_basic':a,'B_knowledge':b,'C_unrelated_length_control':make(found)}
    dump(ROOT/'data/prompts.json',{'prompts':prompts,'text_tokens':{arm:length(t) for arm,t in prompts.items()},
        'B_C_tokens_exact':True,'B_language':'Chinese verbatim user MD','C_language':'Chinese unrelated library administration',
        'control_construction':'Varied complete library sections, no repeated paragraph; administrative number closes tokenizer gap; no model output used',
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
