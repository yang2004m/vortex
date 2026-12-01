from pathlib import Path
import json,hashlib,ast,subprocess,sys
R=Path(__file__).resolve().parents[1]
def rd(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def dump(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
p=rd(R/'protocol.json');p['budget'].pop('no_automatic_third_experiment',None);p['original_pilot_binding_sha256']=p.pop('source_pilot_binding_sha256');p.pop('source_pilot_root');dump(R/'protocol.json',p)
f=R/'code/run_long.py';z=f.read_text(encoding='utf-8');z=z.replace("P['source_pilot_root']","P['source_long_root']");ast.parse(z);f.write_text(z,encoding='utf-8')
f=R/'review/journal_view_server.py';z=f.read_text(encoding='utf-8')
a="for line in raw.splitlines():\n  try:out.append(json.loads(line))\n  except json.JSONDecodeError:continue # concurrent final incomplete appended line only"
b="for index,line in enumerate(raw.splitlines(keepends=True)):\n  try:out.append(json.loads(line))\n  except json.JSONDecodeError:\n   if index==len(raw.splitlines(keepends=True))-1 and not line.endswith('\\n'):break\n   raise"
assert a in z;z=z.replace(a,b).replace("'absolute_step':301","'absolute_step':1201").replace("'step':301","'step':1201").replace("==301","==1201")
ast.parse(z);f.write_text(z,encoding='utf-8')
# Documentation is frozen before actual optimizer work.
(R/'README_训练说明.md').write_text('''# 三组固定4800步续训

用户2026-10-25明确要求“三种都进行4800的训练”，取代此前条件续训停止决定。A基础/B极光知识/C等长度无关文本均从各自已完成的1200全状态继续到固定4800步，新增10800唯一更新；旧1200不重复执行。不从零训练，也不是再加4800步。

训练275图、开发46图，原日期与SHA排除、原prompt、输入和所有有效框目标、语言q/v LoRA、冻结视觉主干、AdamW1e-4/batch4/constant等不变；common.py与上一轮逐字节相同。4800的样本顺序来自原seed26序列延长，前1200逐条相同，三组配对。

每200步完整保存adapter144键/optimizer/scaler/RNG；最终4800固定，不按中途分数挑权重。完成全部三组训练并锁住2400/3600/4800共9状态后，统一414次新生成。旧120/300/600/900/1200共690条原始回答精确SHA绑定复用，不重推。greedy160tokens/90秒，异常与空框都保存，不追问追框。

单框36图普通逐框F1；多框6图任意预测命中任意人工框strictIoU>.5即TP1，多余框不扣分；未中则FN1且有预测FP1。负图4张单独误检，全46图48目标的完整逐框F1也保留，不平均不同F1。另列IoU>.3/.7、格式/超时/截断和漏检/计分FP/原图坐标。已看过的46图仅是开发曲线，不是新盲测。

总新增开始上限11280（含恢复重放，不能隐藏），总wall24小时含所有恢复，产物<=4GiB、D剩余>=20GiB。旧原始源、服务7946/7947/7948/7950/7951与标注均只读。新结果7952；GPU进度从追加journal推导，GPU不再原子替换可被查看器打开的进度JSON。任何失败保留原件，证原supervisor退出并核最新完整checkpoint/绑定才同配置恢复；有部分generation时禁止自动恢复，先核全部原记录，不重复生成。

预检最多3次合成优化、0次真实优化、0生成；963输入重建并验证三份1200完整状态往返一致。原synthetic1->2下一步磁盘恢复逐位一致测试保留。冻结后不改code/data/deps/web/protocol/根说明或依赖；必要review修复另留原错误/源/绑定，不绕训练SHA。

计算exit0后同作者CPU审计全部10800唯一步骤、实际开始/完成、54常规检查点与恢复检查点、414新+690旧原始回答、CSV与原图SHA/坐标/分组/终态无梯度；再实际读图4预选病例×人工/三组固定4800输出。不是独立P2/专家真值。最终完整交付后暂停，不自动继续到更大预算。
''',encoding='utf-8')
# Minimal durable preflight supervisor: 3 synthetic updates only, no real training/generation.
(R/'code/supervise_preflight.py').write_text('''from pathlib import Path
import json,subprocess,sys,os,time
R=Path(__file__).resolve().parents[1]
p=json.loads((R/'protocol.json').read_text(encoding='utf-8-sig'))
claim=R/'review/preflight_claim.json'
with claim.open('x',encoding='utf-8') as f:json.dump({'supervisor_pid':os.getpid(),'started_unix':time.time()},f)
with (R/'logs/preflight_stdout.log').open('ab') as out,(R/'logs/preflight_stderr.log').open('ab') as err:
 child=subprocess.Popen([p['runtime_python'],'-B',str(R/'code/preflight_long.py')],cwd=R,stdout=out,stderr=err,stdin=subprocess.DEVNULL,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
 (R/'review/preflight_process.json').write_text(json.dumps({'supervisor_pid':os.getpid(),'launcher_pid':child.pid,'started_unix':time.time()}),encoding='utf-8')
 code=child.wait()
(R/'review/preflight_exit.json').write_text(json.dumps({'exit_code':code,'supervisor_pid':os.getpid(),'ended_unix':time.time()}),encoding='utf-8')
print(json.dumps({'preflight_exit':code}),flush=True)
sys.exit(code)
''',encoding='utf-8')
# Parse every new source and verify that only control/I/O, budget and source-stage handling differ.
for path in list((R/'code').glob('*.py'))+list((R/'review').glob('*.py')):ast.parse(path.read_text(encoding='utf-8-sig'),filename=str(path))
S=Path(p['source_long_root']);assert hashlib.sha256((R/'code/common.py').read_bytes()).hexdigest()==hashlib.sha256((S/'code/common.py').read_bytes()).hexdigest()
assert 'pipeline_status.json' not in (R/'code/run_long.py').read_text(encoding='utf-8')
assert len(p['training']['checkpoints'])==18 and p['training']['checkpoints'][-1]==4800
result=subprocess.run([sys.executable,'-B',str(R/'review/journal_view_server.py'),'--test'],capture_output=True,text=True);assert result.returncode==0,result.stderr
fixture=json.loads(result.stdout);assert fixture['state']=='PASS';dump(R/'review/journal_fixture_tests.json',fixture)
# Ensure a corrupt completed record is rejected, not silently omitted by progress display.
import importlib.util
spec=importlib.util.spec_from_file_location('journal_view_for_test',R/'review/journal_view_server.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
t=R/'review/io_fixture/corrupt_complete.jsonl';t.write_text('{bad record}\\n',encoding='utf-8')
# Explicit newline (the persisted fixture itself may contain a literal backslash during builder construction).
t.write_text('{bad record}'+chr(10),encoding='utf-8')
try:m.records(t)
except json.JSONDecodeError:pass
else:raise AssertionError('Corrupt complete journal line must not be ignored')
result={'state':'PASS','numerical_core_exact_sha256':hashlib.sha256((R/'code/common.py').read_bytes()).hexdigest(),'new_optimizer_steps':10800,'source1200_steps_not_repeated':True,'new_generation_budget':414,'fixed_new_stage_count':9,'all_asts_parse':True,'journal_fixture':fixture,'corrupt_completed_journal_is_rejected':True,'actual_optimizer_updates_in_this_test':0,'actual_generations_in_this_test':0}
dump(R/'review/control_fixture_tests.json',result);print(json.dumps(result))
