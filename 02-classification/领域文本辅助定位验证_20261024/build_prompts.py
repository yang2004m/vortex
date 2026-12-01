from pathlib import Path
import hashlib,json,sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"deps"))
from transformers import AutoProcessor
def read(p):return json.loads(Path(p).read_text(encoding="utf-8-sig"))
def dump(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding="utf-8")
P=read(ROOT/"protocol.json")
knowledge=("Auroral vortex-like structures can appear as curled, folded, twisted, or winding distortions of an auroral band. "
"They may occur as a single structure or as several structures along an arc. "
"Use coherent visible contours to judge their organization and extent, including fainter connected parts, rather than brightness alone. "
"The projected appearance can vary; a perfect S, a closed loop, or a complete circle is not a required template. "
"A bright fragment alone is insufficient evidence of a vortex. "
"A single image cannot establish physical rotation, vorticity, lifetime, or current direction. "
"Apply these notes only where the image supports them.")
unrelated=("A fictional library maintains a catalogue of printed publications. Each record contains an author entry, a publication title, a language field, a publisher entry, and a revision date. "
"The catalogue distinguishes editions from later reprints and preserves earlier catalogue versions. A clerk checks transcription consistency when a publication changes its title. "
"Bibliographic records can be exchanged between library branches without changing the publications themselves. An archive accession number identifies a catalogue record. "
"The archive keeps administrative notes separately from publication contents. Staff record the provenance of corrections so that another clerk can trace a revision later. "
"Library borrowing policies and publisher records serve administrative purposes. A catalogue is an organizational aid for its staff and readers.")
proc=AutoProcessor.from_pretrained(P["model_path"],local_files_only=True,trust_remote_code=False)
def wrap(notes):return "Reference notes:\n"+notes+"\n\nTask:\n"+P["prompt"]
def ntext(text):
 messages=[{"role":"user","content":[{"type":"image"},{"type":"text","text":text}]}]
 prefix=proc.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
 return len(proc.tokenizer.encode(prefix,add_special_tokens=False))
B=wrap(knowledge);target=ntext(B)
words=unrelated.split();chosen=""
for n in range(1,len(words)+1):
 cand=" ".join(words[:n])
 if ntext(wrap(cand))<=target:chosen=cand
 else:break
# Fixed punctuation padding controls text token count; no image/score-guided selection.
while ntext(wrap(chosen))<target:
 nxt=chosen+"."
 if ntext(wrap(nxt))==ntext(wrap(chosen)):nxt=chosen+" entry"
 assert ntext(wrap(nxt))<=target
 chosen=nxt
C=wrap(chosen);assert ntext(B)==ntext(C)
prompts={"A_basic":P["prompt"],"B_knowledge":B,"C_unrelated_length_control":C}
dump(ROOT/"data/prompts.json",{"prompts":prompts,"text_prefix_tokens":{a:ntext(t) for a,t in prompts.items()},"B_C_text_prefix_tokens_exact_match":True,"construction":"one fixed literature-informed prompt; control constructed by tokenizer length only; no real-image generation or scores used"})
sources=[
 {"id":"Li2024","title":"Mesoscale Auroral Curls in Antarctica","url":"https://doi.org/10.1029/2023GL107889","year":2024,"used_paraphrase":"Vortex-like structures along auroral arcs have varied curl/fold/spiral forms; observed mesoscale curls can be twisted structures.","scope":"morphology context, no physical-scale threshold inferred from an uncalibrated frame"},
 {"id":"Maetschke2023","title":"A possible mechanism for the formation of an eastward moving auroral spiral","url":"https://doi.org/10.3389/fspas.2023.1240081","year":2023,"used_paraphrase":"Auroral bands can distort into spiral structures occurring singly or in series.","scope":"no event-specific current, winding direction or rotation claim transferred to labels"},
 {"id":"Ivchenko2005","title":"Multispectral observations of auroral rays and curls","url":"https://doi.org/10.1029/2005GL022650","year":2005,"used_paraphrase":"Observed auroral arcs contain curl/fold morphology; temporal streaming requires sequence observations.","scope":"no inference of velocity or physical vorticity from a single frame"}]
dump(ROOT/"data/knowledge_sources.json",{"sources":sources,"retrieval_date_Asia_Shanghai":"2026-10-24","prompt":knowledge,
 "literature_vs_operationalization":{"source_supported":"curl/fold/spiral variation; individual/series along a band; dynamics require additional observations",
 "investigator_operational_heuristics":"follow visible coherent extent including faint portions; brightness alone insufficient; no mandatory perfect S or full closed circle. These are the hypothesis tested, not a proved necessary/sufficient natural definition."},
 "no_test_specific_text":True,"no_coordinate_or_target_count_in_notes":True,"copyright":"short original paraphrases only, no full-paper corpora stored"})
ann=read(ROOT/"data/source_annotations.json")["images"];ann={a["image_id"]:a for a in ann}
evals=read(ROOT/"data/eval_inputs.json")["records"]
dump(ROOT/"data/prior_predictions.json",{"scope":"cached historical model outputs, practical reference only, human model-assisted label bias disclosed; different training budgets",
 "records":[{"id":r["id"],"image_sha256":r["sha256"],"models":ann[r["id"]]["source_predictions"]} for r in evals]})
print(json.dumps({"prefix_tokens":{a:ntext(t) for a,t in prompts.items()},"evaluation_images":len(evals)}))
