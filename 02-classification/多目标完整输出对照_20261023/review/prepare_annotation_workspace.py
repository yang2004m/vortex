from pathlib import Path
import json,ast,hashlib,shutil,importlib.util,sys,copy,datetime
root=Path(__file__).resolve().parent.parent;ui=root/'review/human_annotation_workspace';src=Path('C:/Users/DeepLearningGroup/Desktop/classification/classification/形态到极光定位桥梁_20261018');assert not ui.exists()
for d in ['code','web','data','review','results']:(ui/d).mkdir(parents=True,exist_ok=True)
source=(src/'code/bridge_common.py').read_text(encoding='utf-8');tree=ast.parse(source);wanted=['sha256','atomic_json','read_json','utc_now','load_protocol','verify_sources','validate_annotation'];segments={n.name:ast.get_source_segment(source,n) for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in wanted};assert len(segments)==7
common='from __future__ import annotations\nimport hashlib,json,math,os,re,time\nfrom pathlib import Path\nfrom datetime import datetime,timezone\nROOT=Path(__file__).resolve().parents[1]\n\n'+'\n\n'.join(segments[n] for n in wanted)+'\n';needle='    os.replace(temp, path)';assert needle in common
common=common.replace(needle,'    for attempt in range(40):\n        try:\n            os.replace(temp,path);break\n        except PermissionError:\n            if attempt==39:raise\n            time.sleep(.05)')
(ui/'code/bridge_common.py').write_text(common,encoding='utf-8');shutil.copyfile(src/'code/review_server.py',ui/'code/review_server.py')
html=(src/'web/index.html').read_text(encoding='utf-8');html=html.replace('逐张审阅原图，以人工确认的局部结构建立定位标注。','48张候选完整复核 · 不显示模型预测 · 标注保存到D盘独立副本。');html=html.replace('本轮暂按<strong>局部卷曲或卷绕</strong>识别涡旋，框覆盖您判定的局部结构，<strong>不要求形成完整的 270° 圈</strong>。一般弧线不能仅凭亮度判为涡旋；无法认定时请标为“不确定”。曲线仅作可选的结构辅助记录。','沿用既有涡旋目标的参考定义，逐一框出可确认的局部卷曲或卷绕结构。请完整检查整张图，不能只根据亮度判定。相邻结构的归属、S形或其他形态无法确定时，请标为“不确定”并备注，勿强行判正负。曲线仅为可选记录。');(ui/'web/index.html').write_text(html,encoding='utf-8')
for f in ['candidates.json','annotations.json']:shutil.copyfile(src/'data'/f,ui/'data'/f)
(ui/'protocol.json').write_text(json.dumps({'annotation':{'definition_version':'local_vortex_v1'},'scope':'human-only independent mutable annotation workspace; all images read-only; no model prediction prefill; train24/dev12/test12 candidate split preserved; not external blind data','current_model_training_uses_this_workspace':False},ensure_ascii=False,indent=2),encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
entries=[{'path':str(f),'bytes':f.stat().st_size,'sha256':sha(f)} for f in [ui/'code/bridge_common.py',ui/'code/review_server.py',ui/'web/index.html',ui/'protocol.json',ui/'data/candidates.json']]
(ui/'source_binding.json').write_text(json.dumps({'files':entries,'source_code_origin':str(src),'source_annotation_sha256':sha(src/'data/annotations.json'),'original_source_not_modified':True,'annotation_state_mutable_not_frozen':str(ui/'data/annotations.json')},ensure_ascii=False,indent=2),encoding='utf-8')
# Test isolated disposable dataset. Never confirm a human annotation in the48-item workspace.
sys.path.insert(0,str(ui/'code'));import bridge_common,review_server
fixture=root/'review/annotation_test_fixture'
for d in ['data','review','results']:(fixture/d).mkdir(parents=True,exist_ok=True)
cand=json.loads((ui/'data/candidates.json').read_text(encoding='utf-8'));anns=json.loads((ui/'data/annotations.json').read_text(encoding='utf-8'));first=cand['records'][0];single=next(a for a in anns['records'] if a['id']==first['id']);assert all(a['status']=='unreviewed' and not a['human_confirmation'] for a in anns['records']);main_ann_sha=sha(ui/'data/annotations.json');old_ann_sha=sha(src/'data/annotations.json')
(fixture/'protocol.json').write_bytes((ui/'protocol.json').read_bytes());(fixture/'data/candidates.json').write_text(json.dumps({**cand,'records':[first]}),encoding='utf-8');(fixture/'data/annotations.json').write_text(json.dumps({**anns,'records':[single]}),encoding='utf-8')
bridge_common.ROOT=fixture;review_server.ROOT=fixture;store=review_server.ReviewStore();checks={}
def expect_error(fn,typ):
 try:fn()
 except typ:return True
 raise AssertionError('Expected rejection absent')
checks['unreviewed_not_negative']=store.progress()['completed_negative']==0
checks['completion_without_named_human_rejected']=expect_error(lambda:store.save({'id':first['id'],'expected_revision':0,'annotation':{**single,'status':'complete'}}),review_server.APIError)
checks['nonfinite_coordinates_rejected']=expect_error(lambda:store.save({'id':first['id'],'expected_revision':0,'annotation':{**single,'status':'draft','boxes':[[float('nan'),0,10,10]]}}),review_server.APIError)
response=store.save({'id':first['id'],'expected_revision':0,'annotation':{**single,'status':'draft','notes':'AUTOMATED FIXTURE ONLY; not human confirmation'}});checks['draft_saved_only_in_fixture']=response['annotation']['revision']==1 and not response['annotation']['human_confirmation']
checks['stale_revision_rejected']=expect_error(lambda:store.save({'id':first['id'],'expected_revision':0,'annotation':single}),review_server.APIError)
checks['unknown_image_id_rejected']=expect_error(lambda:store.image('not_in_manifest'),review_server.APIError)
checks['write_outside_workspace_rejected']=expect_error(lambda:bridge_common.atomic_json(root/'review/outside_fixture_forbidden.json',{}),ValueError)
checks['real48_annotations_unchanged']=sha(ui/'data/annotations.json')==main_ann_sha and sha(src/'data/annotations.json')==old_ann_sha
assert all(checks.values());(root/'review/annotation_backend_checks.json').write_text(json.dumps({'state':'pass','checks':checks,'real_workspace_completed_annotations':0,'automated_draft_only_in_separate_fixture':True,'ui_source_binding_sha256':sha(ui/'source_binding.json'),'time':datetime.datetime.now(datetime.timezone.utc).isoformat()},ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'workspace':str(ui),'checks':checks,'human_completed':0,'url_after_launch':'http://127.0.0.1:7946/'},ensure_ascii=True))
