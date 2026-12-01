from pathlib import Path
import json,hashlib,datetime
ROOT=Path('D:/classification/MD知识单组B1200步实验_20261026')
OUT=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,obj):
    with (OUT/name).open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2)
now=datetime.datetime.now(datetime.timezone.utc).isoformat()
audit=read(ROOT/'review/integrity_audit.json')
assert audit['state']=='PASS' and audit['unique_successful_updates']==1200
for name,key in [('worker_exit.json','worker_launcher_exit_code'),('audit_exit.json','exit_code'),('supervisor_exit.json','exit_code'),('train_wrapper_exit.json','exit_code')]:assert read(ROOT/'review'/name)[key]==0
gallery={r['id']:r for r in read(ROOT/'results/gallery.json')['records']}
cases=[('I019f477d2b690128ab7c','I019f','原图为斜向亮光带；最终青框显示在中下部局部弯折附近。基线显示0个有效框。'),('I03213011218af88d6273','I0321','原图有上方亮团及下方斜亮线；最终青框显示在右下区域。旧框开关显示两处黄虚线参考框，关闭后消失。基线显示0个有效框。'),('I07bf7733773fd5750948','I07bf','原图上部有较亮弧带，下部有斜向光带；最终青框位于下部光带局部。基线显示0个有效框。'),('I5c984b3f2cc209382987','I5c98','原图较暗、含弱光带；最终青框在偏左中部。基线显示0个有效框。展开原始回答可见[[286,475,386,575]]，与显示坐标对应。')]
records=[]
for ident,short,observation in cases:
    r=gallery[ident];assert sha(ROOT/r['path'])==r['sha256']
    pred={}
    for stage in ['0:B_knowledge','1200:B_knowledge']:
        p=r['predictions'][stage];assert sha(ROOT/p['output_path'])==p['output_sha256']
        pred[stage]={'path':p['output_path'],'sha256':p['output_sha256'],'boxes':p['parsed']['boxes'],'schema_ok':p['parsed']['schema_ok']}
    final_name=short+('_final1200_full.jpg' if short=='I019f' else '_final1200.jpg')
    shots=[final_name,short+'_initial.jpg']
    records.append({'id':ident,'filename':r['filename'],'image_sha256':r['sha256'],'observation':observation,'predictions':pred,'screenshots':[{'path':n,'sha256':sha(OUT/n)} for n in shots]})
sources={n:sha(ROOT/n) for n in ['binding.json','protocol.json','results/gallery.json','results/summary.json','results/实验记录.md','results/训练损失.csv','results/开发损失.csv','results/原图坐标.csv','results/原始回答清单.csv','results/格式异常.csv','review/integrity_audit.json','review/pilot_visual_cases.json','web/index.html']}
visual={'state':'PASS','time':now,'scope':'Technical display correspondence only; human correctness remains pending','browser':'Actual Codex in-app browser http://127.0.0.1:7962/ tab23','four_preselected_cases':records,'viewed_final_panels':4,'viewed_initial_panels':4,'reference_toggle_verified':True,'raw_answer_toggle_verified':True,'manual_labels_submitted':0,'all46_visually_reviewed':False,'source_sha256':sources,'extra_reference_screenshot':{'path':'I0321_reference_on.jpg','sha256':sha(OUT/'I0321_reference_on.jpg')},'unused_initial_viewport_capture':'I019f_final1200.jpg shows loss section only; not counted as a case panel'}
save('technical_visual_acceptance.json',visual)
receipt={'state':'TECHNICAL_DELIVERY_COMPLETE','time':now,'binding_sha256':sources['binding.json'],'protocol_sha256':sources['protocol.json'],'integrity_audit':'PASS','technical_visual_acceptance':'PASS','human_prediction_correctness_review':'pending','actual_successful_updates':1200,'actual_update_starts':1200,'real_AMP_attempts':1200,'AMP_skips':0,'replayed_successful_updates':0,'new_generations':92,'development_loss_forwards':92,'new_preflight_optimizer_updates':0,'inherited_preflight_synthetic_updates':3,'inherited_preflight_two_token_generations':1,'cancelled_A_history':{'completed':200,'started':201,'uncertain_or_unsubmitted':1,'state_used':False},'all_four_durable_exit_codes':0,'automatic_correctness_scoring':False,'automatic_extension':False,'next_GPU_task':'NOT_STARTED; human requested discussion only','source_sha256':sources,'format_anomalies':read(ROOT/'results/summary.json')['format_anomalies'],'audit_scope':audit['scope'],'CE_limitation':audit['CE_limitation']}
save('completion_receipt.json',receipt)
(OUT/'复现清单.md').write_text('''# B单组1200步：复现与交付清单

本轮为原Qwen3-VL-4B-Instruct起点、完整MD逐例输入、275训练/46已用开发、seed26、batch4/micro1、AdamW1e-4常量、语言q/v rank8 LoRA、冻结视觉与连接、answer-only CE。固定最终1200，300/600/900只保存；不挑最佳，不追问追框。

绑定与protocol SHA见completion_receipt.json，全部原代码和数据保持冻结。初态与4检查点完整状态的144键、优化器有限值等见原integrity_audit.json。原始输出和tokenID见results/predictions。92次生成含初始+MD46与B1200的46；开发CE92次，无评估更新。

实际1200次开始/1200成功/0 AMP跳步/0成功重放。新预检优化0；继承历史预检3次合成优化、1次两token生成分列。旧取消A为201开始/200完成，第201未完成或未提交；不使用A权重、不计入B。

四份durable exit0及完整性PASS已核。浏览器实际读取4预选病例最终和基线共8幅图，另核旧框开关和原回答；截图与SHA见technical_visual_acceptance.json。没有提交人工真假标签，没有声称全46读图。

仅同作者本地完整性核验，不是独立P2。CE只重汇总保存的标量，不从logits独立重算。28条格式异常按原始记录保留，不修复、不重新生成。完整性PASS不代表准确性PASS，人工核查待用户完成。未计算F1等正确性指标。

访问http://127.0.0.1:7962/，选择最终1200或未训练Qwen＋相同MD。人工记录独立保存，不改旧标注，不触发GPU。

重现实验应新建独立根、先核依赖与数据SHA、审查预算；本清单不是再次启动当前根的命令。当前任务不自动延长，后续仅讨论方案。
''',encoding='utf-8')
print(json.dumps({'state':receipt['state'],'cases':4,'panels':8,'sources':len(sources)},ensure_ascii=False))
