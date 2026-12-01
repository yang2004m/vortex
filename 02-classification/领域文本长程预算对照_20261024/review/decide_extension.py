"""Prospective user-authorized development gate. Never launches GPU work."""
from pathlib import Path
import json,sys,hashlib
from datetime import datetime,timezone
R=Path(__file__).resolve().parents[1]
def rd(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def check(base,final):
 eps=1e-12
 return {'full_F1_gain_at_least_5pp':final['full']['f1']-base['full']['f1']>=.05-eps,'single_F1_gain_at_least_5pp':final['single']['f1']-base['single']['f1']>=.05-eps,'FN_decreased':final['full']['fn']<base['full']['fn'],'FP_not_increased':final['full']['fp']<=base['full']['fp'],'negative_FP_not_increased':final['full']['negative_FP_per_image']<=base['full']['negative_FP_per_image']+eps,'multi_hit_count_not_decreased':final['multi']['tp']>=base['multi']['tp']}
def fixtures():
 b={'full':{'f1':.50,'fn':20,'fp':10,'negative_FP_per_image':.5},'single':{'f1':.60},'multi':{'tp':3}}
 f={'full':{'f1':.60,'fn':15,'fp':9,'negative_FP_per_image':.5},'single':{'f1':.70},'multi':{'tp':3}}
 assert all(check(b,f).values())
 import copy
 for group,key,value in [('full','f1',.54),('single','f1',.64),('full','fn',20),('full','fp',11),('full','negative_FP_per_image',.75),('multi','tp',2)]:
  bad=copy.deepcopy(f);bad[group][key]=value;assert not all(check(b,bad).values())
 edge=copy.deepcopy(f);edge['full']['f1']=.55;edge['single']['f1']=.65;assert all(check(b,edge).values())
 return {'state':'PASS','fixtures':8,'gain_is_absolute_F1_not_relative_percent':True,'FP_FN_and_group_safeguards':True}
def main():
 binding=rd(R/'review/conditional_extension_source_binding.json')
 for f in binding['files']:assert sha(R/f['path'])==f['sha256']
 auth=rd(R/'review/conditional_extension_authorization.json');assert auth['new_long_run_generations_started_at_recording']==0
 if not (R/'review/numeric_audit.json').exists() or not (R/'review/visual_acceptance.json').exists():
  print(json.dumps({'state':'WAIT_CURRENT_NUMERIC_AND_REAL_VISUAL_ACCEPTANCE','new_training_started':False}));return
 assert rd(R/'review/numeric_audit.json')['state']=='PASS' and rd(R/'review/visual_acceptance.json')['state']=='PASS'
 s=rd(R/'results/summary.json');out=[]
 for arm in auth['eligible_arms']:
  def rows(step):
   return {'full':next(z for z in s['all_target_curve'] if z['arm']==arm and z['step']==step and z['iou']==.5),'single':next(z for z in s['grouped_curve'] if z['arm']==arm and z['step']==step and z['iou']==.5 and z['metric']=='single_box_F1'),'multi':next(z for z in s['grouped_curve'] if z['arm']==arm and z['step']==step and z['iou']==.5 and z['metric']=='multiple_any_hit_F1')}
  base=rows(120);final=rows(1200);criteria=check(base,final);out.append({'arm':arm,'base120':base,'final1200':final,'full_F1_delta':final['full']['f1']-base['full']['f1'],'single_F1_delta':final['single']['f1']-base['single']['f1'],'criteria':criteria,'eligible':all(criteria.values())})
 choices=[x for x in out if x['eligible']];choices.sort(key=lambda x:(-x['final1200']['full']['f1'],-x['final1200']['single']['f1'],x['final1200']['full']['fn'],x['final1200']['full']['fp'],x['arm']))
 selected=choices[0]['arm'] if choices else None;source=None
 if selected:
  lock=rd(R/'results/stages.lock.json');source=next(z for z in lock['stages'] if z['arm']==selected and z['step']==1200);assert sha(source['path'])==source['file_sha256']
 decision={'state':'PASS_CONDITIONAL_DECISION','time':datetime.now(timezone.utc).isoformat(),'authorization_sha256':sha(R/'review/conditional_extension_authorization.json'),'current_summary_sha256':sha(R/'results/summary.json'),'numeric_audit_sha256':sha(R/'review/numeric_audit.json'),'visual_acceptance_sha256':sha(R/'review/visual_acceptance.json'),'arms':out,'eligible':bool(choices),'selected_arm':selected,'selected1200_source':source,'allowed_action':'Prepare one separate frozen1200to2400 development extension only' if choices else 'Do not start extra training; preserve reports and wait for the user','extra_training_started_by_this_script':False,'no_recursive_extension':True,'fixtures':fixtures()}
 (R/'review/extension_decision.json').write_text(json.dumps(decision,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');print(json.dumps(decision,ensure_ascii=True),flush=True)
if __name__=='__main__':
 if '--test' in sys.argv:print(json.dumps(fixtures()))
 else:main()
