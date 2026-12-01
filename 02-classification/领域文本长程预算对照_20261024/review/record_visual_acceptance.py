from pathlib import Path
import json,hashlib,csv,math
from datetime import datetime,timezone
R=Path(__file__).resolve().parents[1]
def rd(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def close(a,b):return len(a)==len(b) and all(len(x)==len(y) and all(abs(float(v)-float(w))<1e-9 for v,w in zip(x,y)) for x,y in zip(a,b))
assert rd(R/'review/numeric_audit.json')['state']=='PASS'
assert rd(R/'results/launcher_exit_91820.json')['exit_code']==0
for f in rd(R/'review/audit_source_binding.json')['files']:assert sha(R/f['path'])==f['sha256']
assert sha(R/'binding.json')=='bab14f7c9b8f4a322e0212ed635c6a09eb11cb5924ac45d82226d3d9956dd20b'
caseplan=rd(R/'review/pilot_visual_cases.json');assert caseplan['generations_when_selected']==0
G=rd(R/'results/gallery_data.json');arms=G['arms'];byid={z['id']:z for z in G['records'] if z['step']==1200}
observations={
'I5c984b3f2cc209382987':('negative','人工栏没有绿色框；三组均在画面中部偏左亮带弯折处画黄色框。A框较大、位置更高；B/C较小且偏下。按现有人工负图标签，三组各计一个误检。'),
'I03213011218af88d6273':('multi','人工两框分别在左侧偏下和右侧中部的弯折亮带。A框落在上方更亮区域，B框在偏上中央，与两个人工目标位置不同；C输出空列表。该例三组均未命中任何人工框，不能按多框宽松口径算成功。'),
'I019f477d2b690128ab7c':('single1','人工框位于左下向右上延伸的亮带中部弯折。三组黄色框均覆盖该处；A/C大小位置接近，B框向上延伸更多。页面均列TP1/FP0/FN0。'),
'I07bf7733773fd5750948':('single2','人工框位于图像下部斜亮带的小弯折处。三组均在同一局部画框，B框略高且略大，C稍窄；页面均列TP1/FP0/FN0。')}
coords=list(csv.DictReader((R/'results/prediction_coordinates.csv').open(encoding='utf-8-sig',newline='')))
checks=[]
for c in caseplan['records']:
 r=byid[c['id']];tag,obs=observations[c['id']];im=R/'web/images'/(c['id']+'.jpg');assert sha(im)==c['sha256']
 captures=[]
 for half in ('top','bottom'):
  p=R/'review/visual_acceptance_evidence'/(tag+'_'+half+'_pair.jpg');assert p.is_file() and p.stat().st_size>5000
  captures.append({'path':p.relative_to(R).as_posix(),'sha256':sha(p),'panels':['user_confirmed','A_basic'] if half=='top' else ['B_knowledge','C_unrelated_length_control']})
 models={}
 for arm in arms:
  p=R/'results/predictions/step_1200'/arm/(c['id']+'.json');raw=rd(p);m=r['models'][arm]
  assert raw['raw_output']==m['raw_output'] and raw['image_sha256']==c['sha256'] and raw['step']==1200
  rows=sorted((z for z in coords if z['id']==c['id'] and z['arm']==arm and z['step']=='1200'),key=lambda z:int(z['box_index']))
  b=[[float(z[k]) for k in ('x1','y1','x2','y2')] for z in rows];assert close(b,m['boxes'])
  models[arm]={'raw_file':p.relative_to(R).as_posix(),'raw_sha256':sha(p),'raw_output':raw['raw_output'],'original_xyxy':m['boxes'],'metric':m['metrics']}
 checks.append({'id':c['id'],'filename':c['filename'],'image_sha256':sha(im),'human_boxes':r['gt'],'observation_from_actual_CUA_screenshots':obs,'captures':captures,'models':models})
filters=rd(R/'review/visual_acceptance_evidence/filter_checks.json');assert filters['stage']==1200
assert [(z['kind'],z['position']) for z in filters['checks']]==[('single','1 / 36'),('multi','1 / 6'),('negative','1 / 4'),('all','1 / 46')]
ui=rd(R/'review/visual_acceptance_evidence/single2_render_coordinates.json');r=next(z for z in checks if z['filename']==ui['filename']);assert ui['stage']==1200 and len(ui['panels'])==4
for i,p in enumerate(ui['panels']):
 assert p['viewBox']=='0 0 440 440' and p['image_width']=='440' and p['image_height']=='440'
 expected=r['human_boxes'] if i==0 else r['models'][arms[i-1]]['original_xyxy']
 actual=[[b['x'],b['y'],b['x']+b['width'],b['y']+b['height']] for b in p['rects']];assert close(actual,expected)
assert not (R/'review/visual_acceptance.json').exists(),'Preserve existing visual acceptance before any revision'
receipt={'state':'PASS','time':datetime.now(timezone.utc).isoformat(),'purpose':'Actual browser rendering and export consistency acceptance; does not mean model accuracy is good','observer':'root same author, not an independent expert','observation_origin':'Root actually opened and read the eight saved browser screenshots before writing this receipt; the script only verifies source bindings and coordinate consistency','browser_url':'http://127.0.0.1:7951/review/index.html','fixed_stage':1200,'selected_cases':4,'panels_actually_inspected':16,'all46_visually_inspected':False,'preselection_file_sha256':sha(R/'review/pilot_visual_cases.json'),'gallery_sha256':sha(R/'results/gallery_data.json'),'labels_sha256':sha(R/'data/eval_labels.json'),'coordinate_csv_sha256':sha(R/'results/prediction_coordinates.csv'),'numeric_audit_sha256':sha(R/'review/numeric_audit.json'),'filter_checks':filters,'coordinate_UI_check':'440x440 SVG viewBox with original image-pixel xyxy; selected case all4 rendered panels match gallery and prediction coordinate CSV without rounding','table_check':'Actually read all stage rows in browser AX including the fixed1200 metrics and negative FP per image; screenshot retains final rows, narrow viewport can scroll horizontally','cases':checks,'evidence_files':[{'path':p.relative_to(R).as_posix(),'sha256':sha(p)} for p in sorted((R/'review/visual_acceptance_evidence').iterdir()) if p.is_file()],'limitations':['Human/model-assisted boxes are the current annotation source, not newly established expert truth','The negative and multi-target failures observed are retained as failures, not relabeled or re-asked']}
p=R/'review/visual_acceptance.json';p.write_text(json.dumps(receipt,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
bound=[Path(__file__),p]+[x for x in (R/'review/visual_acceptance_evidence').iterdir() if x.is_file()]
(R/'review/visual_acceptance_source_binding.json').write_text(json.dumps({'scope':'Same-author actual-browser visual acceptance records, separate from frozen training binding','files':[{'path':p.relative_to(R).as_posix(),'sha256':sha(p)} for p in sorted(bound)]},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'state':'PASS','actual_cases':4,'actual_panels':16,'coordinate_and_csv_check':'PASS','visual_acceptance_sha256':sha(R/'review/visual_acceptance.json')}))
