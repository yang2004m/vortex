# 极光形态学文本知识库：中文参考版

本目录为英文初版的中文参考材料，保留相同的文献编号、知识编号和文本编号。英文原始文件仍位于上一级目录，未被改写。

## 如何阅读

- **`aurora_embedding_texts_中文.csv`**：80条描述的中文版本，`description`为中文，`description_en`为对应英文。适合直接阅读。
- **`aurora_embedding_texts_中英对照.csv`**：原始字段完整保留，新增以`_zh`结尾的译文字段，例如`description_zh`。
- **`aurora_embedding_texts_中文.jsonl`**：中文描述的JSONL版本，保留原始布尔值类型。
- **`aurora_literature_中英对照.csv`**：全部169篇候选文献，增加中文题名、摘要、期刊及相关状态译文。作者姓名、DOI、年份和链接保持原样。原摘要为空的记录仍为空，不补写内容。
- **`selected_literature_中英对照.csv`**：34篇初筛文献的中英对照资料。
- **`aurora_morphology_knowledge_中英对照.csv`**：原始证据、可观察特征、时序特征、物理解释和证据类型的对照译文。`original_evidence`始终保留论文英文节选；`original_evidence_zh`仅为其译文，不是论文中文原文。
- **`aurora_temporal_knowledge_中英对照.csv`**：需要时间序列才能判断的特征。
- **`aurora_physical_knowledge_中英对照.csv`**：物理解释，不能直接当作单帧图像事实。
- **`dataset_A_minimal_中文.csv`**：20条最小描述，两个确定主类各10条。
- **`dataset_B_literature_grounded_中文.csv`**：10条文献派生描述，仍包含需要复核的阴性与歧义条目。
- **`dataset_C_full_中文.csv`**：全部80条描述。
- **`dataset_verified_only_中文.csv`**：本轮已核对的4条正类描述，不足以单独组成二分类实验。
- 各子集另有`_中英对照.csv`；审计表和近似表达复核表也有对照版本。
- **`aurora_quality_report_中文.md`**：原质量报告本身已为中文，直接收录。
- **`字段与术语说明_中文.md`**：字段、标签和术语的中文解释。

## 翻译方式与边界

本版文献元数据及摘要采用机器翻译；80条核心描述由LLM逐条重译检查，核心知识条目另作术语修正。没有经过空间物理专家逐条审校。翻译成功不代表科学核验通过。遇到歧义请以英文证据和原论文为准。

译文不会提高原始条目的可信度；`verified`、`needs_manual_review`、`confidence`、`is_ambiguous`保持原始状态。原库80条描述中仍有76条待人工复核，11条Fold仍为歧义类别。本次翻译没有新增文献证据、图像标注或实验结果。

英文库中的全部描述为B类文献派生文本或D类LLM生成候选。D类描述引用的文献只提供基础定义，不代表原论文实际观测到描述中的每个组合情景。

机器翻译可能将hook、curl、fold等词作日常语义处理，或使否定、条件与几何关系不够准确。特别注意“未观察到卷绕”和“确定不存在涡旋”并不等价；“表现出卷绕几何”也不等于“观测到真实旋转”。

原始缓存、检索API返回数据、Python脚本及英文文献证据不作整体中文替换，继续保留在英文目录，供溯源和复现。中文参考包包含数据表译文与中文说明；不包含原始缓存副本。

## 实验使用

中文版供理解、审阅和讨论。若要复现英文文本库策略，请继续使用上一级英文文件中的`description`。若刻意比较中文与英文文本，应将语言作为独立实验因素，保持同一`text_id`对应关系，单独报告结果，不能将中文译文当作新增独立证据。

```python
from pathlib import Path
import pandas as pd

root = Path(r"D:/success/aurora_morphology_kb/中文参考版")
df = pd.read_json(root / "aurora_embedding_texts_中文.jsonl", lines=True)
print(df[["text_id", "class_label_zh", "description", "description_en"]].head())
```

CSV采用UTF-8 BOM，便于Windows Excel直接打开；Pandas可用`encoding="utf-8-sig"`读取。JSONL和Markdown采用UTF-8。中文译文不会改变论文引用方式：请按对应DOI引用原论文，不要把译文或生成描述归为论文作者原话。
