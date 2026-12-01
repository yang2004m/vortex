"""Refine report interpretation after computed diagnostics; preserve the v1 template."""
import sys
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).absolute().parent.parent;sys.path.insert(0,str(ROOT/'code'))
from study import *
old=read(ROOT/'review/packaging_binding.json');verify(old['script']);verify(old['reconstruction'])
text=Path(old['script']['path']).read_text(encoding='utf-8')
needle="    lines += ['', '程序表示任务上的收益与真实定位收益需要分别判断。简单平滑背景、窄程序形态范围、稀少真实框和冻结通用编码器仍可能限制迁移；本实验不能单独证明哪项是因果原因。',"
replacement="""    retrieval_old=[r['retrieval'] for r in diagnostic['summary'] if r['arm']==CONTROL]
    retrieval_new=[r['retrieval'] for r in diagnostic['summary'] if r['arm']==ARM]
    diagnostic_note=('本次固定程序检索中，原448与本轮均为100%，检索率没有提高；本轮仅降低对比损失、扩大正对与另一实例之间的相似度间隔。该任务已经饱和，不能据此说获得了新的自然涡旋识别能力。' if all(v==1. for v in retrieval_old+retrieval_new) else '程序路径检索率及损失需要分别读取，不把间隔增大直接等同自然涡旋识别能力。')
    lines += ['', diagnostic_note,
        '', '该辅助目标区分程序路径实例，而自然目标定位需要在同类目标的外观和形态变化间保持语义一致。实例区分、断裂构造及简单背景可能与真实任务存在偏差；这是本轮负结果提示的待验证解释，不能从这一次实验断言因果来源或否定合成到真实迁移的总体路线。',
        '', '程序表示任务与真实定位需要分别判断。简单平滑背景、窄程序形态范围、稀少真实框和冻结通用编码器仍可能限制迁移；本实验不能单独证明哪项是因果原因。',"""
assert needle in text;text=text.replace(needle,replacement)
target=ROOT/'review/finish_stage2_v2.py';assert not target.exists();target.write_text(text,encoding='utf-8')
immutable(ROOT/'review/packaging_binding_v2.json',dict(created_utc=utc_now(),script=entry(target),reconstruction=old['reconstruction'],formal_binding=old['formal_binding'],
    preserved_v1=entry(ROOT/'review/packaging_binding.json'),computed_diagnostic=entry(ROOT/'results/synthetic_diagnostic.json'),
    reason='Computed retrieval already100% in both conditions. Report must distinguish margin/loss reduction from an accuracy gain; interpretation is post-result and explicitly tentative. No change to training, predictions or evaluation.'))
print('Prepared separately signed report v2; original template and binding retained.',flush=True)
