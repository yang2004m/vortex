# 上次标注方法审计

本次审计日期：2026-11-13。依据现存源码、推理配置快照、原始响应、失败历史及release_validation.json；没有重跑旧推理。

## 实际模型与调用

- 上次视觉生成模型的本地标识为`D:/success/Qwen3-VL-4B`，架构为`Qwen3VLForConditionalGeneration`。Qwen系列由阿里巴巴／Qwen团队提供；本次实际推理由本地PyTorch/Transformers执行，没有远程视觉API提供商。
- 不能仅凭本地目录名认证精确Hub仓库ID或权重版本。先前README引用`Qwen/Qwen3-VL-4B-Instruct`使用文档，不能据此把它当作已核实的权重来源。权重哈希保存在旧结果`local_checkpoint_sha256.json`。
- `src/morphology_audit/infer.py`明确调用`from_pretrained(...local_files_only=True...)`和`model.generate`，使用bitsandbytes NF4、fp16、SDPA。主推理为贪心，20张重复试验使用temperature=.35、top_p=.9。
- **确实调用了Qwen。**本轮禁止重用这些模型标注。本次新代码不导入旧infer模块，避免连带加载任何Qwen类。
- 在该标注代码、配置和调用记录中，未发现其他视觉API调用；也未发现Qwen3-VL-Embedding被用于产生此次形态字段。此结论限定于本次审计的处理流程，不代表整个AuroraAlign从未使用Embedding。

## 标签实际来自哪里

| 内容 | 上次实际来源 |
|---|---|
| 343条格式合规的形态、视觉证据与特征字段 | 本地Qwen对目标与1.5倍上下文的生成式输出；不是Codex逐图原生标注 |
| 11条Unknown/uncertain拒判 | `quarantine_failures.py`程序将多次不合规／枚举照抄响应隔离；不属于模型成功分类 |
| needs_review、优先级、冲突标志 | `export.py`确定性规则，如低对比、重复分歧、字段矛盾 |
| 0目录候选框 | `prepare.py`固定尺度窗口、视场代理及亮度对比排序；属于传统图像处理候选策略 |
| 39,648条match/partial/mismatch/unknown | `compatibility.py`手写文本条件表＋程序布尔规则，**不是Codex逐对视觉判断，也不是逐文本直接视觉API判断** |
| 112条文本的条件映射 | 先前会话编写的解释性映射；未由专家核验 |

`compatibility.py`没有调用Embedding余弦相似度，但确实用标签与特征条件规则代替了逐对图像—文本理解。例如从`winding_evidence=absent`推导spiral/curl反证；未测属性大量保留unknown。规则中存在不能充分覆盖原句细节的风险。

## Codex上次实际直接观察的范围

上次会话曾通过图片工具查看20张试验的三张带自动标签审查图集，也查看过更早的少量带框总览，用于抽样检查；这不等于Codex为354张逐图生成了原生形态标签。上次正式表的标签来源应按上表记录，不能追溯改称Codex原生视觉结果。

## 质量与提示偏差

- 20张重复试验核心一致率55%，不足以认证形态正确性。>=.5是预设工程筛查门槛，不能当科学合格线。
- 提示模板把候选值写成`spiral|curl|...`，原始响应中确实出现了照抄竖线字符串及全类别枚举；`context_needed`模板值为true，最终全部354个区域也输出true，存在明显模板偏差可能。
- Diffuse出现324次，不能把柔焦弧带直接等同于弥散极光。
- 343条“格式合规”不代表343条“科学正确”。52份失败历史包含格式重试与隔离记录，不是52张不同失败图像。
- 所有原图和151份原标注文件哈希复核通过；旧结果禁止直接训练。这些溯源措施有价值，但不能补足模型可靠性。

## 本轮纠正协议

本轮用当前Codex会话的图像输入直接观看新渲染的目标、上下文、完整原图三联图；不向任何Qwen、AuroraAlign或其他视觉API发起推理。脚本仅渲染、保存、验证字段和展开Codex明确写出的逐文本判断，不基于类别、关键词、像素规则或Embedding生成新标签／相容性。

标注来源写为`Codex native multimodal session`，提供商为OpenAI；本环境未暴露可验证的精确部署模型ID，不能捏造。全部结果为`auto_unverified`，不作为专家真值。
