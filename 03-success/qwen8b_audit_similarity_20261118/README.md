# 8B-Instruct 与审核描述相似度：完整配对实验

范围按用户确认：1060 张有新版审核 JSON 的原图、1260 个对应 patch，总计 2320 项。未包含其余没有新版 JSON 的原图。

## 输入与配对

- 参考目录：`data/杨卓强审核/output_evidence_v2/train|val/001|002`，仅主 JSON，排除复核 JSON。
- 原图目录：`data/杨卓强审核/image`；原图逐字节复制，无框。Patch 从这些原图按 `bbox_xyxy_pixels` 裁剪，右下边界不包含；不使用已有标框图。
- 每个输入分别交给 BF16 `Qwen3-VL-8B-Instruct`，仅图像和固定通用形态提示。参考描述、解释、正负标签均不提供给模型。
- 主参考：`description_zh`。辅助参考：`description_zh + explanation_zh`。整图主参考拼接该图所有区域的描述，因此它是区域描述集合，不能当作完整整图标注。

## 分数

用官方 `Qwen3-VL-Embedding-2B`，默认统一指令 `Represent the user's input.`，分别编码生成文本和参考文本；转 float32，重新 L2 归一化后计算余弦。这是文本—文本相似度。

错配基线在同输入类型、同 train/val 和同 001/002 分组内，排除同一原图，以种子42抽最多20条其他图的参考描述。另记录同图其他 patch 的错配均值（适用时），以及完整分组参考库内的正确参考检索排名。并列取乐观排名，重复参考无法靠检索区分。

相似度衡量语义接近，不等于结构描述正确率、人工审核一致率或涡旋检测准确率。原目录分组不视作人工确认类别。

## 结果

- `report.html`：原图/patch、模型描述、JSON 描述、分数的逐项对照；可筛选、搜索、排序、翻页。
- `results.json`：全部2320项、文本、分数、坐标、来源与哈希。
- `summary.json`：分组统计。
- `generated.jsonl`：逐条原始生成结果（可断点续跑，按 id 取最后一条）。
- `generation_config.json`：实际提示词与生成参数。各条结果记录批量、用时、输出token数、显存与截断状态。
- `text_vectors.pt`、`similarity_matrix_*.npz`：服务器上的向量与相似度矩阵。

服务器目录：`/root/autodl-tmp/qwen/aurora_audit_20261118`。使用已验证环境 `/root/autodl-tmp/qwen/venv`，SDPA、BF16、确定性贪心解码。原图与 patch 分别生成文本，不将两者或 JSON 答案同时提供给 Instruct。
