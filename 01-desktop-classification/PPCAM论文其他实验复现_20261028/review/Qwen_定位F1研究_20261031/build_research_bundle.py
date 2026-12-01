"""Write research artifacts only. No torch/model use; no training launch."""
from pathlib import Path
import csv,json,hashlib,datetime
O=Path(__file__).resolve().parent
papers=[
('SEIC','Self-Enhanced Image Clustering with Cross-Modal Semantic Consistency','Li et al.',2026,'https://ojs.aaai.org/index.php/AAAI/article/view/39506','用户提供正式版PDF方法/结果/图2；出版页核查','先语义对齐、再视觉LoRA，二阶段监督目标有区别','聚类指标不等于定位；WordNet/均衡先验不宜直接搬入极光','核心迁移启发'),
('Qwen3VL','Qwen3-VL Technical Report','Qwen Team',2025,'https://arxiv.org/html/2511.21631v2','架构/预训练/grounding段核读；本地源码与config独立核查','视觉编码器、merger、DeepStack及LLM已构成跨模态模型','官方大规模训练与本地领域微调不同；不能转用其基准分数','架构基础'),
('CoVFT','CoVFT: Context-aware Visual Fine-tuning for Multimodal Large Language Models','Zhou et al.',2026,'https://arxiv.org/html/2603.21077v2','引言/方法概览及问题定义核读','视觉微调效果依赖任务与配置；存在上下文相关视觉优化问题','不证明极光已有同样机制，也不保证其MoE适合6GiB','视觉适配风险对照'),
('Groma','Groma: Localized Visual Tokenization for Grounding Multimodal Large Language Models','Ma et al.',2024,'https://arxiv.org/html/2404.13013v1','架构/区域提议/编码/训练段核读','将区域位置与语义关联分解、保留全局和局部表示','其检测预训练规模和专用tokenizer不能省略后声称原法复现','区域定位路线'),
('Ferret','Ferret: Refer and Ground Anything Anywhere at Any Granularity','You et al.',2023,'https://arxiv.org/abs/2310.07704','作者摘要/元数据核查','坐标与连续区域特征联合；区域级对话与难负例数据','不是只增加解释文字便会获得相同区域能力','区域解释设计'),
('BLIP2','BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models','Li et al.',2023,'https://proceedings.mlr.press/v202/li23q.html','正式会议页摘要/元数据核查','冻结编码器与轻量桥接也是成立的设计路线','Qwen并非Q-Former结构，不能无代价替换连接方式','连接层替代参考'),
('Shikra',"Shikra: Unleashing Multimodal LLM’s Referential Dialogue Magic",'Chen et al.',2023,'https://arxiv.org/abs/2306.15195','作者摘要/元数据核查','自然语言坐标输入输出与指代对话可共存','不证明少量极光数据即可学会精确边界','坐标与解释兼容'),
('Kosmos2','Kosmos-2: Grounding Multimodal Large Language Models to the World','Peng et al.',2023,'https://arxiv.org/abs/2306.14824','作者摘要/元数据核查','带区域位置的图文对可监督grounding','不是仅凭通用文本知识获得定位','区域数据需求'),
('Florence2','Florence-2: Advancing a Unified Representation for a Variety of Vision Tasks','Xiao et al.',2023,'https://arxiv.org/abs/2311.06242','作者摘要/元数据核查','任务提示与结构化视觉输出可以统一','大规模高质量标注贡献不能忽略；小参数不保证本域更好','专用定位比较候选'),
('Pix2Seq','Pix2seq: A Language Modeling Framework for Object Detection','Chen et al.',2021,'https://arxiv.org/abs/2109.10852','作者摘要/元数据核查','目标检测可表示成离散token序列','不能把坐标CE一概称为不能优化定位；仍需有效任务数据','保留序列框基线'),
('GroundingDINO','Grounding DINO: Marrying DINO with Grounded Pre-Training for Open-Set Object Detection','Liu et al.',2023,'https://arxiv.org/abs/2303.05499','作者摘要/元数据核查','语言引导候选与跨模态检测融合','开放词汇不等于零样本就会识别极光涡旋','候选与cross-modal参照'),
('GREC','GREC: Generalized Referring Expression Comprehension','He et al.',2023,'https://arxiv.org/abs/2308.16182','作者摘要/元数据核查','区域指代需要覆盖无目标、单目标、多目标','经典单目标REC准确率不等于整图目标检测F1','任务定义与空输出'),
('SAHI','Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection','Akyon et al.',2022,'https://arxiv.org/abs/2202.06934','作者摘要/元数据核查','切片与局部查看是小目标检测的可检验路线','裁剪可能丢失形态上下文；不是Qwen局部路线的直接结果','原图+裁剪对照'),
('DETR','End-to-End Object Detection with Transformers','Carion et al.',2020,'https://arxiv.org/abs/2005.12872','作者摘要/元数据核查','集合预测、对象查询和一对一匹配','训练匈牙利匹配不自动等于本文F1评估实现','多框几何头参考'),
('GIoU','Generalized Intersection over Union: A Metric and A Loss for Bounding Box Regression','Rezatofighi et al.',2019,'https://arxiv.org/abs/1902.09630','作者摘要/元数据核查','用可微几何目标补充坐标距离','argmax后的整数生成结果不能直接声称可微回传','几何头损失'),
('LoRA','LoRA: Low-Rank Adaptation of Large Language Models','Hu et al.',2021,'https://arxiv.org/abs/2106.09685','作者摘要/元数据核查','固定基础权重、低秩残差适配','少参数不等于无激活显存成本；论文效果不直接转移到极光','轻量适配基础'),
('QLoRA','QLoRA: Efficient Finetuning of Quantized LLMs','Dettmers et al.',2023,'https://arxiv.org/abs/2305.14314','作者摘要/元数据核查','量化冻结基座与低秩适配可结合','不证明本地视觉反向与双图输入一定容纳于6GiB','本地预算约束'),
('CLIP','Learning Transferable Visual Models From Natural Language Supervision','Radford et al.',2021,'https://arxiv.org/abs/2103.00020','作者摘要/元数据核查','图文配对可形成可迁移语义表示','整图语义对应没有保证精确区域边界','跨模态特征参照'),
('SoftSampling','Soft Sampling for Robust Object Detection','Wu et al.',2018,'https://arxiv.org/abs/1806.06986','作者摘要/元数据核查','缺失标注可能把真实目标错误当背景','不能据其随机删标实验推算当前人工漏标比例','未知区域处理'),
('eViL','e-ViL: A Dataset and Benchmark for Natural Language Explanations in Vision-Language Tasks','Kayser et al.',2021,'https://arxiv.org/abs/2105.03761','作者摘要/元数据核查','解释需要单独评估，可结合人工质量评价','语言流畅度不能证明因果忠实或框正确','解释评估'),
('ViGoRL','Grounded Reinforcement Learning for Visual Reasoning','Sarch et al.',2025,'https://arxiv.org/abs/2505.23678','作者摘要/元数据及项目机制核查','显式视觉坐标和多轮缩放可用于有依据的视觉推理','不是极光检测F1实验；RL资源和监督成本需另核','后续主动查看参考'),
('VisualGroundedThinking','Thinking with Visual Grounding','Zhang et al.',2026,'https://arxiv.org/abs/2606.16122','作者摘要/元数据核查','将自然语言依据绑定点/框，分别监督空间证据','其计数/空间推理结果不等于本任务检出率','有依据解释的近期参考'),
]
fields=['id','title','authors_short','year','primary_url','reading_depth','supports','transfer_limit','use']
rows=[dict(zip(fields,x),search_cross_validated=False) for x in papers]
def js(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def csvwrite(p,rs,keys):
 with p.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rs)
js(O/'literature_evidence.json',rows);csvwrite(O/'literature_evidence.csv',rows,fields+['search_cross_validated'])
md=['# 文献证据矩阵','',f'共 {len(rows)} 项研究。方法核读和摘要核查分别标注，不等于全部精读全文。年份按所链接版本初稿或正式版；没有把预印本统一称作已录用会议论文。','', '双引擎检索：4 主题均执行 OpenAlex 与 AnySearch；AnySearch 返回 0，cross_validated 为 0。下表引用另经第一方原文／出版页核查，不伪称双源匹配。','', '| 研究 | 阅读范围 | 可借鉴内容 | 迁移限制 |','|---|---|---|---|']
for r in rows:md.append(f"| [{r['title']}]({r['primary_url']}) ({r['year']}) | {r['reading_depth']} | {r['supports']} | {r['transfer_limit']} |")
(O/'文献证据矩阵.md').write_text('\n'.join(md)+'\n',encoding='utf-8')
arms=[
 ('L','language_qv_r8','frozen','frozen','bbox_only',300,'视觉适配基线'),
 ('M','language_qv_r8','main_and_3_deepstack_r8','frozen','bbox_only',300,'接口适配'),
 ('V','language_qv_r8','frozen','last4_fused_qkv_r4','bbox_only',300,'视觉领域适配'),
 ('MV','language_qv_r8','main_and_3_deepstack_r8','last4_fused_qkv_r4','bbox_only',300,'共同适配'),
 ('MCAP','capacity_matched_language','frozen','frozen','bbox_only',300,'容量匹配；按实测参数冻结'),
 ('WIN_REGION','winner','winner','winner','bbox_and_verified_regions',300,'区域监督增益'),
 ('WIN_ALIGN','winner','winner','winner','plus_region_semantic_alignment',300,'跨模态一致性增益'),
 ('WIN_REASON','winner','winner','winner','plus_verified_short_explanation',300,'解释的收益及干扰'),
 ('WIN_SELF','winner','winner','winner','plus_calibrated_train_only_pseudolabels',300,'有条件自增强，前置组有效后才考虑'),
]
keys=['arm','language','merger','vision','tasks','proposed_updates','purpose'];a=[dict(zip(keys,r),state='PROPOSED_NOT_LAUNCHED') for r in arms];csvwrite(O/'实验矩阵_待执行.csv',a,keys+['state'])
js(O/'evaluation_protocol_proposal.json',{
 'state':'PROPOSED_NOT_APPLIED','main_metric':'localization_object_micro_F1','classification_F1_is_not_localization_F1':True,
 'main_iou_threshold':0.5,'threshold_operator':'>=','diagnostic_iou_thresholds':[0.3,0.7],
 'coordinates':'continuous original-image xyxy; no rounding before IoU',
 'matching':'per image max-cardinality bipartite matching on eligible edges; tie-break total IoU then deterministic indices',
 'required_ground_truth':'exhaustive human-confirmed target inventory within fixed evaluable domain; prespecified ignore policy',
 'partial_label_reporting':'conditional score only; unmatched predictions are not established biological false targets',
 'formula':'2TP/(2TP+FP+FN)','all_empty_denominator':'N/A; report negative-image false-positive count separately',
 'confidence_threshold':'select on development only; fixed across test','test_policy':'new event/date groups, SHA and parent lineage disjoint from all compared training sources; no model-based image selection',
 'uncertainty':'paired date/event cluster bootstrap; if too few groups report limitation',
 'explanation':'separate visible-fact correctness, region correspondence, unsupported physical claim and uncertainty review',
 'new_model_forwards_this_research':0,'new_optimizer_updates_this_research':0,'new_localization_scores_this_research':0})
schema={'$schema':'https://json-schema.org/draft/2020-12/schema','title':'Proposed aurora localization and evidence output; not actual prediction','type':'object','required':['objects'],'additionalProperties':False,'properties':{'objects':{'type':'array','items':{'type':'object','required':['id','bbox_xyxy','decision','visible_evidence','uncertainty'],'additionalProperties':False,'properties':{'id':{'type':'string'},'bbox_xyxy':{'type':'array','minItems':4,'maxItems':4,'items':{'type':'number'}},'decision':{'enum':['support','reject','uncertain']},'visible_evidence':{'type':'string'},'uncertainty':{'type':'string'},'evidence_regions_xyxy':{'type':'array','items':{'type':'array','minItems':4,'maxItems':4,'items':{'type':'number'}}}}}}},'$comment':'Coordinates original image continuous xyxy. Runtime validates bounds/order and unique IDs. Evidence regions require actual annotated support; optional, not invented. Schema does not validate scientific truth.'}
js(O/'输出schema_草案.json',schema)
facts=json.loads((O/'verified_local_facts.json').read_text(encoding='utf-8'));facts['B_split_audit']={'train_dates':110,'development_dates':21,'date_intersection':0,'scope':'date list fields; does not assert all possible parent/event duplicates exhausted'};js(O/'verified_local_facts.json',facts)
outputs=['Qwen极光定位_研究与实施方案.md','文献证据矩阵.md','literature_evidence.csv','literature_evidence.json','实验矩阵_待执行.csv','evaluation_protocol_proposal.json','输出schema_草案.json','verified_local_facts.json','source_code_sha.json','attached_paper/source_receipt.json','SEIC对Qwen的具体启发.md']
receipt={'state':'RESEARCH_DELIVERED_NO_EXPERIMENT_STARTED','created_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'scope':'Qwen localization F1, cross-modal consistency, vision encoder adaptation, grounded short explanation','training_remains_paused':True,'new_model_forwards':0,'new_optimizer_updates':0,'new_localization_F1_computations':0,'annotation_sources_opened_read_only':True,'frozen_runs_modified':False,'agents_spawned':0,'primary_papers_reviewed_at_declared_depth':len(rows),'dual_engine_cross_validated':0,'remaining_research_dependencies':['exhaustive evaluation annotations','human confirmation of reason drafts','future explicit experiment start and bounded GPU preflight'],'files':{}}
for name in outputs:
 p=O/name
 if p.exists():receipt['files'][name]={'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size}
js(O/'research_completion_receipt.json',receipt)
print(json.dumps({'papers':len(rows),'files':len(receipt['files']),'state':receipt['state'],'new_model_forwards':0,'new_optimizer_updates':0},ensure_ascii=False))
