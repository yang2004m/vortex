import json,csv,collections,hashlib
from pathlib import Path
R=Path(__file__).parent;s=json.loads((R/'build_stats.json').read_text(encoding='utf-8'))
lit=list(csv.DictReader((R/'aurora_literature.csv').open(encoding='utf-8')));texts=list(csv.DictReader((R/'aurora_embedding_texts.csv').open(encoding='utf-8')))
selected=list(csv.DictReader((R/'selected_literature.csv').open(encoding='utf-8')))
report=f'''# 极光形态文本库质量报告

构建日期：2026-11-12（Asia/Shanghai）。版本：0.1，研究候选库，需要领域专家验收。

## 实际交付与目标差距

- 检索合并后 {s['candidate_papers']} 篇候选，按相关性人工初筛 {s['selected_papers']} 篇（selected_literature.csv）。初筛包含背景与方法论文，不等同于全部具有精细几何证据。
- {s['crossref_records']} 篇取回 Crossref DOI 记录，{s['candidate_papers']-s['crossref_records']} 篇未取得注册记录；Crossref 元数据返回不代表全文内容已核验。
- 知识表 {s['knowledge_records']} 条，关联 {s['independent_evidence_papers']} 篇独立论文。其中只有8条为具体形态/术语知识，其余为明确标记 context 的摘要证据线索，不能用于推导细粒度几何。
- 初版描述 {s['texts']} 条，而非目标400条。未通过循环替换同义词扩充；当前证据与审阅能力不足以支持400条经过核验且形态信息独立的文本。
- Type B={s['source_types'].get('B',0)}，Type D={s['source_types'].get('D',0)}，Type A=0，Type C=0。所有人工风格候选仍标D，因为实际由LLM编写，没有冒充人类专家。
- 待人工审阅文本 {s['manual_review_texts']} 条。verified_only仅{s['verified_only']}条，而且都为正类，不能单独支持二分类实验。verified只表示本轮文本与证据核对，不表示领域专家认可。

## 检索、访问与核验边界

八组检索分别请求OpenAlex与Crossref，保留原始JSON。另实际运行技能的OpenAlex/AnySearch双引擎检索，结果存sources/hybrid_search.json；AnySearch返回0条，不能声称双引擎交叉验证成功。以Crossref和OpenAlex的元数据补充核对，DOI相同才合并；无DOI记录按规范化题名合并，因此候选数可能包括未识别的版本重复。

Crossref部分请求遇到429；对核心来源补取注册记录。literature_screening_audit.csv记录引擎、查询、题名相似度、两库年份和首作者，年份/题名差异标记复核；未将作者全名单差异自动视为通过。Crossref的出版年与OpenAlex索引年可能不同。DOI未逐一通过doi.org落地页HTTP解析，状态不表示该检查已完成。

直接下载并判断含正文的HTML仅{s['full_text_locally_retrieved']}篇；其余{s['candidate_papers']-s['full_text_locally_retrieved']}篇没有在本地取得已确认全文。full_text_available意为“本次直接下载确认含正文”，不是全球开放获取状态。Wiley直接请求403，但浏览检索工具可阅读Nowada 2023、Li 2024和Sado等2025的官方正文；核心知识的source_location记录具体段落。未据此声称已获取其余正文。EGU网页有时仅返回摘要页，采用保守正文标记。

## 数量与年份

子类：{json.dumps(s['subtypes'],ensure_ascii=False)}。

主类：{json.dumps(s['classes'],ensure_ascii=False)}。V3全部ambiguous，排除于确定二分类集合。

候选年份分布（空值/None为未知，不作真实年份）：

{json.dumps(s['years'],ensure_ascii=False)}

已初筛论文年份分布：{json.dumps(dict(sorted(collections.Counter(x['year'] for x in selected).items())),ensure_ascii=False)}。

## 自动检查与语义复核

描述生成前后均{s['texts']}条；完全重复{s['exact_duplicates']}条，词数{s['word_count_range'][0]}–{s['word_count_range'][1]}，满足15–50词建议。CSV/JSONL逐条对应、外键完整性、hard negative标签及V3歧义一致性已检查。

采用词级TF-IDF一元/二元组余弦筛查，阈值0.15仅用于宽松召回，得到{s['near_duplicate_pairs']}对，见near_duplicate_review.csv；没有据此自动删除。不是Qwen或其他语义Embedding，相似度数值不具有跨模态意义。未确认“语义高度重复为0”；已确认高度语义重复数仍未知。多个spiral描述共享“围绕局部中心卷绕”的事实，多个arc描述共享平滑开曲线，必须按parent_knowledge_id聚合，不能视作独立证据。跨类词汇重叠常来自否定或不同拓扑关系，不能机械判为冲突。

未运行领域专家盲审、外部语法工具或真实图像匹配验收。D类全部verified=false、needs_manual_review=true；B类非涡旋文本也标待审，因为文献的arc/diffuse标签本身不保证画面中没有混合curl。

## 形态歧义与科学限制

1. Fold不是自动阳性；本库11条fold候选均ambiguous。未获用户原始二分类标注规则及图像，无法替代其操作定义。
2. Curl尺度定义有文献差异。Nowada等2023综述的经典curl与Li等2024的mesoscale curl不按像素尺度统一；不在单帧描述中写物理尺寸、速度或旋转手性。
3. 多弧可以同时包含curl。负类是限定可见区域的设计原型，不代表原论文的所有multiple-arc事件为阴性。
4. Diffuse可有条带、斑块和复杂结构。不能由“没有spiral关键词”推得阴性；应按软边界、开曲线等可观察形态审阅。
5. H类10条均是有明确开放几何的条件负原型。鱼眼边缘曲率不能确认真实投影伪影；未知相机标定时不宣称成因。完全看不清卷绕的复杂结构应拒判，不作为可靠H负例。
6. D类包含文献定义之上的组合设计（如亮度变化、遮挡、相邻结构），共同paper_id仅指基础定义，不证明论文实际观测过该组合。
7. 单帧只能显示winding几何，不能证明真实旋转；时序与物理机制已另表保存。空间尺度、波长、速度在文献摘要中可保留，但不进入主文本描述。
8. A/B/C三个实验子集仍含候选状态字段，使用前必须应用审阅策略。未运行Qwen3-VL-Embedding，未生成Accuracy/F1/AUC或图文相似度。

## 后续验收重点

领域专家需要确认全部D类、B类阴性及fold边界；补充每个亚型更多独立原始证据；对候选版本去重；以原图和标定确认困难负例；人工审阅近似对。将文本版本固定，再比较最小、文献派生和完整候选库，按论文/母知识分组，避免将改写当独立样本进行显著性检验。
'''
(R/'aurora_quality_report.md').write_text(report,encoding='utf-8')
readme='''# Aurora Morphology Knowledge Base — v0.1

English descriptions for exploratory single-frame ground-based ASI image/text similarity. Built 2026-11-12. This is an auditable candidate release, not an expert-approved 400-item benchmark. See aurora_quality_report.md for actual counts and access limitations.

## Files

- aurora_literature.csv: all discovered candidates, including low relevance and unverified records.
- selected_literature.csv: content-screening shortlist; inclusion does not imply usable geometric evidence.
- literature_screening_audit.csv: search provenance, metadata comparisons, access attempts and review flags.
- aurora_morphology_knowledge.csv: eight specific morphology/terminology records plus context-only evidence leads. Only the former support the embedding descriptions.
- aurora_embedding_texts.csv / .jsonl: identical 80 candidate descriptions and typed provenance.
- dataset_A_minimal.csv: 10 examples per binary class, chosen across subtypes; excludes folds and hard negatives. Still contains unreviewed generated descriptions.
- dataset_B_literature_grounded.csv: 10 Type B paraphrases, with conditional negatives and an ambiguous fold; source-grounded does not mean automatically approved for binary classification.
- dataset_C_full.csv: all 80 entries, including ambiguous folds and hard negatives.
- dataset_verified_only.csv: four checked positive paraphrases only; insufficient for a binary experiment by itself.
- aurora_temporal_knowledge.csv / aurora_physical_knowledge.csv: separately stored dynamics and physical interpretations, excluded from description inputs.
- near_duplicate_review.csv: permissive lexical-similarity review queue; not image/text embedding results.
- sources/: cached academic metadata, retrieved public HTML text, and hybrid-search output. harvest.json retains raw merged provenance.

## Labels and interpretation

V1 = spiral; V2 = curl; V3 = fold; N1 = smooth arc; N2 = multiple arcs; N3 = diffuse; H = designed hard-negative geometry. class_label is Vortex, Non-Vortex, or ambiguous. Every V3 is ambiguous pending an agreed binary convention. H is Non-Vortex with is_hard_negative=true. Do not map all folds to Vortex. Spiral versus curl is a prototype distinction with overlapping geometry, not a size-calibrated identification from raw pixels.

For negative prototypes, evaluate the full resolved region for competing positive structures. A generic arc or diffuse classification in a paper does not establish absence of a curl. Exclude ambiguous, masked, or unresolved cases from binary evaluation or report a separate abstention group. Complex unresolvable forms are not reliable hard negatives.

## Field definitions

Literature fields: paper_id stable within this release; title/authors/year/journal from Crossref where available, otherwise OpenAlex; doi normalized lower case; url persistent DOI or index URL; abstract decoded from Crossref XML or reconstructed from OpenAlex inverted index; observation_type reflects explicit abstract wording and otherwise unknown; morphology_keywords are lexical tags; relevance_score is a heuristic ranking, not expert confidence; full_text_available means this run directly retrieved an HTML body with conservative section/length checks; verification_status distinguishes index-only records from Crossref retrieval and title cross-matching. It does not certify every author, DOI landing resolution, or paper content.

Knowledge fields: knowledge_id links paraphrases; paper_id links a paper; morphology_type is a subtype or context; original_evidence is an exact short excerpt (some end mid-sentence for quotation restraint); source_section/source_location identify where to check it; observable_features are derived visual statements; temporal_features and physical_interpretations are separate explanatory notes; evidence_type distinguishes abstract excerpts, publisher-body excerpts and context; confidence is qualitative; needs_manual_review is a boolean. Context-only records are not detailed morphology extractions. Original physical claims are interpretations, not facts inferred from a frame.

Text fields: text_id unique ID; class_label/morphology_subtype as above; description is the standalone English input; source_type A=verbatim literature, B=checked source-derived paraphrase, C=human expert design, D=LLM-created candidate. This release contains B and D only. source_paper_id links the foundational definition, not necessarily every synthetic arrangement; parent_knowledge_id groups shared facts; feature_tags are lexical aids, not validated feature annotations; is_hard_negative/is_ambiguous are booleans; confidence is qualitative; verified indicates the text's source/claim check within this run, not expert certification or generalization; needs_manual_review marks unresolved label or generated-content review. Pandas reads bool columns as bool; CSV serializes True/False, JSONL uses native booleans. All files use UTF-8.

## Load for an experiment

```python
import pandas as pd
from pathlib import Path
root = Path(r"/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/aurora_morphology_kb")
df = pd.read_json(root / "aurora_embedding_texts.jsonl", lines=True)
# Exploratory candidate pool: retain review flags in every exported result.
pool = df[~df.is_ambiguous].copy()
text_inputs = pool.description.tolist()
labels = pool.class_label.tolist()
# Strict reviewed pool currently contains only four positives: do not evaluate a binary classifier on it.
reviewed = df[df.verified & ~df.needs_manual_review & ~df.is_ambiguous]
```

Pass only description to your model's text interface. This repository does not prescribe a possibly changing model API and does not run the embedding model. Keep paper IDs, parent IDs and labels outside the model input. After expert approval, balance classes/subtypes, compare per-description similarity and class prototypes, and account for unequal prototype counts. Report results per image/event and group text paraphrases by parent_knowledge_id; do not count paraphrases as independent scientific evidence. Split event/observation dates when real images become available.

## Build and provenance

Python dependencies: requests, beautifulsoup4, scikit-learn. The skill's hybrid_scholar.py was also executed externally and cached. Run harvest.py for network retrieval, fetch_content.py for additional core records/content, build.py for data/QC, and document.py for reports. Network responses and ranked search results can change; use the delivered harvest.json for exact release reconstruction. A network re-harvest may reorder paper IDs; do not join different releases solely by paper_id—use DOI and release version. No secrets or API keys are included.

Retrieval uses eight keyword groups, Crossref/OpenAlex, and official publisher pages. Wiley direct requests returned403; selected official bodies were read using the browsing tool, with precise source locators retained. No paywall bypass or inferred inaccessible body text was used. Abstracts are source metadata, not search-generated summaries. Publication metadata sometimes differ by indexing date; inspect the audit before treating a record as verified.

## Citation and reuse

Cite the underlying paper DOI attached to each knowledge record for scientific definitions. Cite this local release as “Aurora Morphology Knowledge Base, v0.1, 2026-11-12, LLM-assisted candidate release”, recording its file hashes and all subsequent reviewer changes. Do not attribute generated English to paper authors. Bibliographic abstracts remain subject to original source terms; this release grants no new rights over source material. No human expert authorship, external peer review, image annotations, or measured model performance is claimed.
'''
(R/'README.md').write_text(readme,encoding='utf-8')
with (R/'manifest_sha256.csv').open('w',encoding='utf-8',newline='') as f:
 w=csv.writer(f);w.writerow(['file','sha256'])
 for p in sorted(R.glob('*')):
  if p.is_file() and p.name!='manifest_sha256.csv':w.writerow([p.name,hashlib.sha256(p.read_bytes()).hexdigest()])
print('Reports and manifest written')
