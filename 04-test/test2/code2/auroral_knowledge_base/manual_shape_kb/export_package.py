"""Copy the current morphology catalogue into a self-contained new folder."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import re

HERE=Path(__file__).resolve().parent
WORKSPACE=HERE.parents[1]


def rows(path):
    return [json.loads(s) for s in path.read_text(encoding='utf8').splitlines() if s.strip()]


def encoded_rows(data):
    return ''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n' for r in data).encode('utf8')


def folder(code,name):
    return code+'_'+re.sub(r'[<>:"/\\|?*]','_',name)


def checked_source(name):
    path=(HERE/name).resolve()
    if not path.is_relative_to(WORKSPACE.resolve()) or not path.is_file():
        raise ValueError('Invalid source: '+str(path))
    return path


def plan():
    records=rows(HERE/'regions.jsonl')
    frames=rows(HERE/'frames.jsonl')
    stats=json.loads((HERE/'summary.json').read_text(encoding='utf8'))
    assert len(records)==2549 and len(frames)==5475 and stats['taxonomy_version']=='morphology-2'
    tasks={}
    def add(source,dest,role,expected=None):
        src=checked_source(source)
        if dest in tasks and tasks[dest]['source']!=src:raise ValueError('Destination collision: '+dest)
        tasks[dest]=dict(source=src,path=dest,role=role,expected=expected)
    old_to_new={}
    new_frames=[]
    for old in frames:
        row=dict(old)
        for key,filename,expected in (('original','original.jpg',old['source_sha256']),
                                      ('annotation','annotation.json',old['annotation_sha256'])):
            target='samples/'+old['image_id']+'/'+filename
            add(old[key],target,key,expected)
            old_to_new[old[key]]=target
            row[key]=target
        new_frames.append(row)
    new_records=[]
    for old in records:
        row=dict(old)
        target='samples/'+old['image_id']+'/regions/'+Path(old['crop']).name
        add(old['crop'],target,'raw_crop',old['crop_sha256'])
        old_to_new[old['crop']]=target
        row['crop']=target
        for key in ('annotation','original'):row[key]=old_to_new[old[key]]
        group=folder(old['type_code'],old['type_name'])
        name=Path(old['annotated_card']).name
        target='cards/'+group+'/'+name
        add(old['annotated_card'],target,'annotated_card')
        row['annotated_card']=target
        row['description_text']='cards/'+group+'/'+Path(name).stem+'.txt'
        new_records.append(row)
    for name in ('taxonomy.json','morphology_references.jsonl','embeddings.npz','match_shapes.py'):
        add(name,name,'classification_data')
    return new_records,new_frames,stats,list(tasks.values()),old_to_new


def export(destination,workers):
    records,frames,stats,tasks,old_to_new=plan()
    destination=destination.resolve()
    if not destination.is_relative_to(Path(r'D:\test\test2').resolve()):
        raise ValueError('Destination must remain inside the user-selected D:\\test\\test2')
    if destination==Path(r'D:\test\test2').resolve():
        raise ValueError('Use the dedicated package subdirectory')
    destination.mkdir(parents=True,exist_ok=True)
    manifest=[]
    def target(name):
        result=(destination/name).resolve()
        if not result.is_relative_to(destination):raise ValueError(f'Path escapes destination: {name}; resolved={result!s}; root={destination!s}')
        return result
    # Create and verify directories before concurrent workers write their files.
    parents=sorted({Path(t['path']).parent for t in tasks},key=lambda p:(len(p.parts),str(p)))
    for relative in parents:
        if relative.is_absolute() or relative.drive or '..' in relative.parts:
            raise ValueError('Invalid output directory: '+str(relative))
        path=destination/relative
        if path.exists() and (path.is_symlink() or path.is_junction()):
            raise ValueError('Output directory is a link: '+str(path))
        path.mkdir(parents=True,exist_ok=True)
        if not path.resolve().is_relative_to(destination):
            raise ValueError('Output directory escapes destination: '+str(path))
    output_paths={t['path']:target(t['path']) for t in tasks}
    def save(name,data,role):
        path=output_paths[name] if name in output_paths else target(name)
        if name not in output_paths:path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():
            if path.read_bytes()!=data:raise FileExistsError('Existing different file will not be overwritten: '+str(path))
        else:
            path.write_bytes(data)
        digest=sha256(data).hexdigest()
        if sha256(path.read_bytes()).hexdigest()!=digest:raise ValueError('Copy verification failed: '+str(path))
        return dict(path=name,bytes=len(data),sha256=digest,role=role)
    def copy(task):
        data=task['source'].read_bytes()
        if task['expected'] and sha256(data).hexdigest()!=task['expected']:
            raise ValueError('Source has changed: '+str(task['source']))
        return save(task['path'],data,task['role'])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i,result in enumerate(pool.map(copy,tasks),1):
            manifest.append(result)
            if i%1000==0 or i==len(tasks):print(f'Copied and hash-verified {i}/{len(tasks)} source files',flush=True)
    for row in records:
        text=(f"图号：{row['case_id']}\n原文件：{row['filename']}\n人工框序号：{row['region_index']}\n"
              f"主形态：{row['type_code']} {row['type_name']}\n原图坐标：{row['box']}\n"
              '标签：'+'；'.join(t['group']+'='+t['name'] for t in row['shape_tags'])+'\n\n'
              '形态与回卷说明\n'+row['evidence_zh']+'\n\n'
              '局限与复核提示\n'+row['limitation_zh']+'\n'
              f"主形态待复核：{'是' if row['needs_review'] else '否'}\n"
              f"同中心内卷连接待核对：{'是' if row['winding_evidence_needs_review'] else '否'}\n\n"
              f"原始裁图：{row['crop']}\n原图：{row['original']}\n文字图卡：{row['annotated_card']}\n")
        manifest.append(save(row['description_text'],text.encode('utf8'),'per_image_text'))
    stats=dict(stats,card_folder='cards',export_format='self-contained-morphology-package',
               description_texts=len(records))
    manifest.append(save('regions.jsonl',encoded_rows(records),'metadata'))
    manifest.append(save('frames.jsonl',encoded_rows(frames),'metadata'))
    exported_labels=[]
    record_map={r['case_id']:r for r in records}
    for source in rows(HERE/'retrieval_labels.jsonl'):
        row=dict(source)
        new=record_map[row['case_id']]
        row['crop']=new['crop']
        row['annotated_card']=new['annotated_card']
        row['description_text']=new['description_text']
        exported_labels.append(row)
    manifest.append(save('retrieval_labels.jsonl',encoded_rows(exported_labels),'metadata'))
    manifest.append(save('summary.json',(json.dumps(stats,ensure_ascii=False,indent=2)+'\n').encode('utf8'),'metadata'))
    manifest.append(save('data.js',('window.MANUAL_SHAPES='+json.dumps(dict(records=records,stats=stats,
        types=stats['type_names'],taxonomy=json.loads((HERE/'taxonomy.json').read_text(encoding='utf8'))['primary_shapes']),
        ensure_ascii=False,separators=(',',':'))+';\n').encode('utf8'),'browser_data'))
    html=(HERE/'index.html').read_text(encoding='utf8')
    manifest.append(save('index.html',html.encode('utf8'),'browser_page'))
    taxonomy=(HERE/'taxonomy.html').read_text(encoding='utf8')
    for old,new in old_to_new.items():taxonomy=taxonomy.replace(escape(old,quote=True),escape(new,quote=True))
    manifest.append(save('taxonomy.html',taxonomy.encode('utf8'),'browser_page'))
    launcher=(WORKSPACE/'open_vortex_atlas.py').read_text(encoding='utf8')
    replacements={"ATLAS=ROOT/'auroral_knowledge_base'/'manual_shape_kb'":"ATLAS=ROOT",
                  "PREFIX='/auroral_knowledge_base/manual_shape_kb/'":"PREFIX='/'",
                  "APP='manual-vortex-morphology-preview'":"APP='manual-vortex-morphology-export'",
                  'list(range(8765,8776))':'list(range(8785,8796))',
                  "parser.add_argument('--port',type=int,default=8765)":"parser.add_argument('--port',type=int,default=8785)"}
    for old,new in replacements.items():
        assert old in launcher,old
        launcher=launcher.replace(old,new)
    manifest.append(save('serve_atlas.py',launcher.encode('utf8'),'launcher'))
    batch='''@echo off
setlocal
if exist "%USERPROFILE%\\anaconda3\\python.exe" (
    "%USERPROFILE%\\anaconda3\\python.exe" -B "%~dp0serve_atlas.py"
) else (
    python -B "%~dp0serve_atlas.py"
)
if errorlevel 1 (
    echo Unable to start the atlas. You can also open index.html directly.
    pause
)
'''.replace('\n','\r\n')
    manifest.append(save('打开图鉴.bat',batch.encode('ascii'),'launcher'))
    table='\n'.join(f"| {code} | {stats['type_names'][code]} | {count} |" for code,count in stats['type_counts'].items())
    readme=f'''# 涡旋形态知识库

双击本文件夹中的 **打开图鉴.bat**，即可启动本机预览并打开图鉴。也可用浏览器打开 [index.html](index.html)。

共 2,549 个手工截图，每个截图都有带文字 PNG 图卡和单独 TXT 说明；全部原始裁图、5,475 张原图与人工标注一并保存。页面和数据全部使用本文件夹内的相对路径。

## 文件位置

- `cards/`：按主形态保存 2,549 张文字图卡及同名 TXT，图像与文字一一对应。
- `samples/`：原图、原始裁图和人工 annotation.json，保留原有字节与内部相对路径。
- `index.html`：多标签图鉴，支持筛选、逐图解释和相似案例。
- `taxonomy.html`：十类主形态及实图示例。
- `regions.jsonl`：每个截图的完整类别、标签、解释、局限、坐标和本包路径。
- `retrieval_labels.jsonl`、`embeddings.npz`：用于后续相似度匹配，图号与向量的 ids 对应。
- `morphology_references.jsonl`：已目视核对的实图参照。
- `copy_audit.json`、`file_manifest.jsonl`：复制覆盖、路径检查及文件哈希清单。

## 分类统计

| 代号 | 主形态 | 截图数 |
| --- | --- | --- |
{table}

每张图有主形态以及紧凑/拉长、方向、宽度、灰度对比等组合标签，全库有 {stats['unique_retrieval_labels']} 个标签值。分类为实图参照初分类，原有候选类别和待复核标记完整保留。主形态待复核 {stats['needs_review']} 处，内卷连接待核对 {stats['winding_connection_needs_review']} 处，二者可以重叠。S/Z 或 C/U 外观标签本身不证明同中心内卷；人工涡旋来源标注另外保留。

## 相似度匹配

在本文件夹中执行 `python -B match_shapes.py --case-id M00035 --top 10`。需要系统 Python 和 NumPy；浏览图鉴只使用 Python 标准库启动本机预览。默认匹配跳过同一观测时刻的文件版本，并兼顾图像向量与形态标签。`--same-class` 限定同类，`--direction-sensitive` 加入方向属性。
'''
    manifest.append(save('README.md',readme.encode('utf8'),'description'))
    # Verify every path used by the browser or the per-frame metadata remains inside the package.
    links=0
    for row in records:
        for key in ('crop','original','annotation','annotated_card','description_text'):
            if not target(row[key]).is_file():raise FileNotFoundError(row[key])
            links+=1
    for row in frames:
        for key in ('original','annotation'):
            if not target(row[key]).is_file():raise FileNotFoundError(row[key])
            links+=1
        annotation=json.loads(target(row['annotation']).read_text(encoding='utf-8-sig'))
        home=target(row['annotation']).parent
        for name in [annotation['original_path']]+[r['crop_path'] for r in annotation['regions']]:
            resolved=(home/name).resolve()
            if not resolved.is_relative_to(destination) or not resolved.is_file():
                raise ValueError('Invalid copied annotation link: '+str(resolved))
    audit=dict(status='passed',manual_regions=len(records),source_images=len(frames),
               annotated_cards=len(records),per_image_texts=len(records),raw_crops=len(records),
               type_counts=stats['type_counts'],unique_retrieval_labels=stats['unique_retrieval_labels'],
               manifest_files=len(manifest),verified_bytes=sum(r['bytes'] for r in manifest),
               internal_record_links_verified=links,source_snapshot_sha256=stats['snapshot_sha256'],
               copied_source_files=len(tasks),source_directory_unmodified=True)
    save('file_manifest.jsonl',encoded_rows(manifest),'manifest')
    save('copy_audit.json',(json.dumps(audit,ensure_ascii=False,indent=2)+'\n').encode('utf8'),'audit')
    print(json.dumps(audit,ensure_ascii=False),flush=True)
    print('EXPORT COMPLETE: '+str(destination),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dest',type=Path,default=Path(r'D:\test\test2\涡旋形态知识库'))
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--plan',action='store_true')
    args=parser.parse_args()
    if args.plan:
        records,frames,stats,tasks,_=plan()
        print(json.dumps(dict(destination=str(args.dest),source_images=len(frames),manual_regions=len(records),
            original_files_to_copy=len(tasks),source_bytes=sum(t['source'].stat().st_size for t in tasks),
            additional_texts=len(records),types=stats['type_counts']),ensure_ascii=False))
    else:
        export(args.dest,args.workers)
