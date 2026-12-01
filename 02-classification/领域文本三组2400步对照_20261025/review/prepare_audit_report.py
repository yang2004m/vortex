from pathlib import Path
import ast,shutil,json,hashlib
R=Path("D:/classification/领域文本三组2400步对照_20261025")
f=R/"review/audit_2400.py";old=f.read_text(encoding="utf-8-sig")
history=R/"review/setup_history";history.mkdir(exist_ok=True);shutil.copy2(f,history/"audit_2400_initial.py")
needle="(R/'2400步验证报告.md').write_text"
assert needle in old
addition="""dev=rd(R/'results/development_loss.json')
 report+=['','## 验证集答案损失','','验证损失为46张已看过开发图的答案token CE，仅无梯度前向；与框IoU/F1不同。三个1200基线及1800、2400均在训练结束、所有新评估检查点锁定之后统一计算，0次参数更新。','','|步数|组别|验证图像平均CE|验证token加权CE|','|---:|---|---:|---:|']
 for d in dev['summary']:
  if d['group']=='all':report.append('|%d|%s|%.6f|%.6f|'%(d['step'],names[d['arm']],d['image_mean_loss'],d['token_mean_loss']))
 report+=['','同时报告训练末50步损失、验证损失及单框/多框/全目标指标。不能仅凭训练损失下降断定定位提高，也不依据最优中间分数更改固定2400终点。414次验证前向单列，不计入276次新生成。']
 """
new=old.replace(needle,addition+needle)
new=new.replace("'actual_visual_checks_pending':True","'development_loss_forward_calls':414,'development_loss_audit':'review/development_loss_audit.json','actual_visual_checks_pending':True")
ast.parse(new);f.write_text(new,encoding="utf-8")
shutil.copy2(Path(__file__),R/"review/prepare_audit_report.py")
print(json.dumps({"state":"PASS","report_includes_development_loss":True,"training_files_changed":False,"real_updates":0,"generations":0}))

