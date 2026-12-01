import json,csv,collections,argparse,hashlib
from pathlib import Path
from infer import OUT
def main():
 p=argparse.ArgumentParser();p.add_argument('--phase',choices=['pilot','batch'],default='pilot');args=p.parse_args();D=OUT/'pilot'if args.phase=='pilot'else OUT
 ann=[json.loads(l)for l in(D/'morphology_annotations.jsonl').read_text(encoding='utf-8').splitlines()];stats=json.loads((D/'annotation_stats.json').read_text(encoding='utf-8'));rows=list(csv.DictReader((D/'text_compatibility_summary.csv').open(encoding='utf-8-sig')));regions={r['region_id']:r for r in json.loads((OUT/'regions.json').read_text(encoding='utf-8'))}
 pos=[a for a in ann if a['source_origin']=='provided_box'];non=[a for a in ann if a['source_origin']=='generated_proposal'];counts=collections.Counter(t for a in pos for t in a['morphology_labels']);clear=[a for a in pos if 'spiral'in a['morphology_labels']and a['winding_evidence']=='clear'];bends=[a for a in pos if 'spiral'not in a['morphology_labels']and any(t in a['morphology_labels']for t in ['curl','hook','bend'])]
 unknown=[a for a in ann if a['review_status']=='needs_review'or a['winding_evidence']=='uncertain'];spec=json.loads((D/'text_condition_spec.json').read_text(encoding='utf-8'));unmeasured=collections.Counter(k for r in rows for k in r['unmeasured_conditions'].split(';')if k)
 text=f'''# ASI形态自动标注质量报告（{args.phase}）

## 实际执行

使用本地Qwen3-VL-4B生成式视觉模型，NF4量化，fp16计算，冻结全部参数，没有训练。实际输入为目标裁剪和宽高各为原框1.5倍的上下文裁剪；上下文按原图边界裁切。完整带框原图保留用于人工复核，没有把类别文件夹名、原始文件名、样本正负标签或测试划分送入视觉提示词。原始响应、推理参数、模型版本和提示词哈希在raw及inference_config.json。

 本报告读取实际完成的{len(ann)}个区域：人工框来源{len(pos)}个、0目录图像自动候选{len(non)}个。全量目标为354个区域（150+204），本阶段期望{stats['expected']}个，有效{stats['valid']}个，缺失或失败{len(stats['invalid_or_missing'])}个。

 上述“有效”仅指结构化导出记录；其中{stats.get('schema_valid_model_annotations',len(ann))}条为通过格式检查的模型标注，{stats.get('schema_failure_unknown_abstentions',0)}条为多次分类输出仍不合规后的管线Unknown拒判。后者不是模型成功分类，annotation_origin及schema_fallback字段明确区分；原始模型视觉证据保留，但其类别、特征及置信不得用于监督。完整失败历史保留在raw_failures，未将拒判偷偷计作成功识别。

 本阶段所有来源context_needed=true的比例为{sum(a['context_needed']for a in ann)/len(ann)if ann else 0:.3f}，Diffuse标签比例为{sum('diffuse'in a['morphology_labels']for a in ann)/len(ann)if ann else 0:.3f}。试验阶段出现所有响应均context_needed=true、Diffuse频率很高的现象，可能有模板偏差或类别概念混用；这些比例不是已经验证的真实需求或真实形态频率。

## 150框来源中的实际形态（本阶段子集）

- 模型标记spiral且winding_evidence=clear：{len(clear)}个。只是自动视觉证据，并非专家确认的Spiral数量。
- 没有Spiral标签、但具有Curl/Hook/Bend之一：{len(bends)}个；三种标签允许共存。
- 各标签出现次数：{json.dumps(dict(counts),ensure_ascii=False)}。这是多标签统计，不可相加作为图像总数。
- 模型认为需上下文的人工框区域：{sum(a['context_needed']for a in pos)}个；所有来源合计{sum(a['context_needed']for a in ann)}个。这表示目标裁剪不足，不能据此确定1.5倍上下文已经足够。若1.5倍后仍不清楚需专家加大视野。
- 所有来源needs_review：{stats['needs_review']}个；待审或卷绕不确定、不可直接参与细粒度监督：{len(unknown)}个。其余auto_unverified也不是已获准训练数据。

## 数据准备与候选偏差

原图和原人工框未覆盖、未修改；本阶段原图哈希复核结果：{stats['source_hashes_unchanged']}。完整manifest保存原文件名、来源ID、原图路径、浮点原框、向外取整的裁剪框、上下文框及派生图路径。小目标阈值为最短边<24px或面积比例<0.002；低对比度像素阈值为p90-p10<25（8位灰度），只是预先固定的质量标记，不是真实形态标签。模型contrast另行保存，两者不互相覆盖。

204张0目录图像各生成最多5个无监督固定尺度候选，按视场内亮度对比度选首个进行视觉标注。没有把目录名当作真实局部阴性。每图只审计一个候选，不能保证发现所有卷曲或代表整图；候选算法偏向高对比度结构、可能漏掉暗弱卷绕。自动候选框及排序均保留。

## 重复稳定性与格式

预先固定20张试验图（两来源各10）接受两次推理；主推理贪心，重复推理temperature=0.35、top_p=0.9，属解码扰动稳定性检查，非独立模型验证。已完成重复{stats['repeat_count']}个，核心字段完全一致率{stats['repeat_core_agreement']}。核心字段为标签集合、卷绕证据及弧连续性；另保存特征一致比例、对比度和上下文判断一致性。其余批量图未声称全部重复测量。

schema约束标签枚举、可见特征三值、布尔值、主观置信范围以及必需键。卷绕证据与Spiral/Curl冲突、低对比、小目标、上下文截断、重复分歧等进入review_priority.csv。预设试验工程门槛为20张均可解析、20次重复有效、核心一致率>=0.5，并检查图集；门槛只用于发现格式与严重不稳定，不能认证科学正确性。

只运行一种视觉模型，没有虚构双模型一致率。置信度为模型主观自评，未经校准。4bit量化、小模型、细节分辨率限制和示例无领域微调都可能影响判断，不能据此认定所有S形或钩形是真实旋涡。

## 泄漏与训练隔离

本审计不加载现有训练权重、不调用训练脚本、不读取outer_fold/测试真值来选择形态或调参，不更新现有模型、划分、文本库和实验配置。候选规则、提示词、条件表在批量前固定。来源类别只供数据枚举与分组报告，不参与推理或相容性判定。

该审计覆盖的数据可能含现有测试事件，因此所有新标签与配对都隔离保存，eligible_for_supervised_training=false。未来若用它们训练，必须仅选择原有训练折、领域人工验收且无事件泄漏的数据；不得用全量审计结果优化文本后继续宣称原测试集未被观察。可靠专家训练配对目前为0。
'''
 (D/'annotation_quality_report.md').write_text(text,encoding='utf-8')
 ranked=sorted(rows,key=lambda r:(-float(r['mismatch_rate']),r['text_bank'],r['text_id']))[:15]
 lines=['# 图像—文本相容性审计\n','方法是**盲态视觉模型观测 + 显式文本条件规则**，不是模型逐一阅读112条文本后直接作出的多模态判断，也不是Qwen Embedding余弦相似度。每条文本的条件及每对判定理由均保存。\n',f'本阶段区域{len(ann)}个，文本112条（v0.1为80，v0.2为32条英文视觉描述），合计{len(ann)*112}对。v0.1中含标签决策的句子保留为unknown。\n','match要求所有映射关键条件均有yes证据；partial为部分yes、余项未测或不清楚；mismatch要求至少一项明确反证；没有足够证据为unknown。重复形态分歧、低可见度或卷绕不确定时优先unknown。没有从正样本来源推导match，也没有从0目录推导mismatch。\n','## 经常出现反证的描述\n','下表是当前候选区域分布中的自动反证率，不等于文本科学错误率；一个准确的Spiral描述在大量Bend区域上mismatch是合理现象。不能据此自动删除文本。\n','|库|文本ID|match|partial|mismatch|unknown|反证率|\n|---|---|---:|---:|---:|---:|---:|']
 for r in ranked:lines.append('|'+ '|'.join([r['text_bank'],r['text_id'],r['match'],r['partial'],r['mismatch'],r['unknown'],f"{float(r['mismatch_rate']):.3f}"])+'|')
 lines+=['\n对应完整英文文本与分母见text_compatibility_summary.csv；逐图证据见image_text_compatibility.csv。\n','## 观测能力不足\n',f'有些文本提到精细尺度、间隙、边缘锐度、暗背景、相对宽窄或复杂实例关系，本次观测schema没有直接测量，必须保留unknown/partial。最常见未测条件：{json.dumps(unmeasured.most_common(15),ensure_ascii=False)}。这反映审计器覆盖限制，不能冒充图像不满足条件的证据。\n','## 可用于何种配对\n','candidate_pairs_for_expert_review.json保存自动match审阅候选，同时保留原标注的质量红旗；所有expert_verified及eligible_for_supervised_training均为false。match仅表示已映射条件被模型观测支持，不代表没有其他图像问题。目前没有可以声称可靠的专家核验训练配对。候选应逐项检查原图、目标与上下文，确认文本中的每个几何限定都可见，然后由人工签署。\n','## 保持Unknown的区域\n','重复推理不一致、对比度低、卷绕不清、遮挡或缺乏上下文、文本关键条件未被测量的区域/文本组合不进入细粒度形态监督。review_priority.csv可填写专家修订；不得覆盖原模型输出。\n']
 (D/'image_text_mismatch_report.md').write_text('\n'.join(lines),encoding='utf-8');print('Reports written:',D,flush=True)
if __name__=='__main__':main()
