import sys,json,datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
u=json.loads((ROOT/'data/uncertain_excluded.json').read_text(encoding='utf-8'))['records']
text='# 标注证据范围\n\n本轮使用用户在独立工作台保存的不可变快照，审核身份字段为y。没有声称该身份已经过极光专家资格认证，也没有独立双人复核或一致性统计。42张明确完成标注；6张由用户明确标为不确定，不从空框推断负类。三张训练负图和两张测试负图均要求具名、整图审核及人工确认。\n\n不确定图在训练前排除，不根据模型预测结果排除。它们包含模糊、太厚或太小、多个结构连在一起而无法判断归属等难例，因此42图上的结果不涵盖这些情形。原有24/12/12分区及全部48图名单仍保留。\n\n'
for x in u:text+='- '+x['filename']+'（'+x['partition']+'）：'+x['annotation']['notes']+'\n'
text+='\n新图从原train4380候选池选择；日期不与历史39图重叠以及文件SHA不重复，只是日期/精确内容隔离。没有据此证明物理事件独立或无重编码近重复，也不称为新的外部盲测。\n\n新标注可能带来目标定义和框范围变化。本轮用同一套新标签同时评价三个固定模型，并保留多个IoU口径、逐框IoU和原始文本；不把历史39上的74.42%或64.29%与这里的新测试分数直接排序。\n\n当前推理为一次整图输出，不给模型目标数量或GT，不添加局部二次验证器。此轮的研究内容是完整人工标注对迁移的作用，并未提出新的学习原理或保证高水平论文录用。\n'
(ROOT/'review/标注证据范围.md').write_text(text,encoding='utf-8')
(ROOT/'review/document_write_repair.json').write_text(json.dumps({'previous_failure':'A documentation-only stdin pipe converted a Chinese filename into question marks and failed before writing the Markdown; training/evaluation unaffected.','repair':'Write UTF-8 Python source to file before execution; no frozen source edited.','document_sha256':__import__('hashlib').sha256((ROOT/'review/标注证据范围.md').read_bytes()).hexdigest(),'time':datetime.datetime.now(datetime.timezone.utc).isoformat()},ensure_ascii=False,indent=2),encoding='utf-8')
print('annotation scope saved UTF-8; training source untouched')
