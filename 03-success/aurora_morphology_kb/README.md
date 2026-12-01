# Aurora Morphology Knowledge Base — v0.1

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
root = Path(r"D:/success/aurora_morphology_kb")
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
