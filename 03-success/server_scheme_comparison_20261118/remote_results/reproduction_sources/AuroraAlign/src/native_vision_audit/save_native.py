"""Serialize explicit Codex-authored decisions. No visual or text inference in Python."""
import json,csv,hashlib,collections,html
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'results/codex_native_vision_20261113'
def csvsave(name,rows):
 with(OUT/name).open('w',encoding='utf-8-sig',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def expand(spec,n):
 sets={}
 for status,s in spec.items():
  if s=='remaining':continue
  ids=set()
  for token in s.split(','):
   if not token:continue
   if '-'in token:
    a,b=map(int,token.split('-'));ids.update(range(a,b+1))
   else:ids.add(int(token))
  assert all(1<=i<=n for i in ids);sets[status]=ids
 for a in sets:
  for b in sets:
   if a!=b:assert not sets[a]&sets[b],(a,b,sets[a]&sets[b])
 missing=set(range(1,n+1))-set.union(*sets.values())
 rem=[k for k,v in spec.items()if v=='remaining'];assert len(rem)<=1
 if rem:sets[rem[0]]=missing
 else:assert not missing
 return {i:status for status,ids in sets.items()for i in ids}
def main():
 manifest={x['native_id']:x for x in json.loads((OUT/'native_manifest.json').read_text(encoding='utf-8'))};decisions=[]
 for p in sorted((OUT/'decisions').glob('*.json')):
  for d in json.loads(p.read_text(encoding='utf-8')):
   if isinstance(d,list):
    ident,labels,wind,continuity,contrast,context,confidence,desc,note,a,b=d
    d=dict(id=ident,labels=dict(item.split(':')for item in labels.split(',')),winding=wind,continuity=continuity,contrast=contrast,context_needed=context,confidence=confidence,description=desc,note=note,A=dict(zip(['match','partial','unknown','mismatch'],a)),B=dict(zip(['match','partial','unknown','mismatch'],b)))
   decisions.append(d)
 assert len({d['id']for d in decisions})==len(decisions)
 banks={}
 for bank,path in [('A',Path('/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/aurora_morphology_kb/aurora_embedding_texts.csv')),('B',Path('/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/aurora_vortex_grounding_kb_v0.2/embedding_visual_descriptions.csv'))]:
  with path.open(encoding='utf-8-sig')as f:banks[bank]=list(csv.DictReader(f))
 annotations=[];pairs=[]
 for d in decisions:
  r=manifest[d['id']];assert all(v in ['clear','partial','insufficient']for v in d['labels'].values())
  assert d['winding']in ['clear','partial','absent','uncertain']
  a=dict(native_id=d['id'],region_id=r['region_id'],image_id=r['image_id'],original_filename=r['original_filename'],original_image=r['original_image'],image_sha256=r['image_sha256'],box_xyxy=r['box_xyxy'],context_xyxy=r['context_xyxy'],morphology_labels=list(d['labels']),label_evidence=d['labels'],winding_evidence=d['winding'],arc_continuity=d['continuity'],contrast=d['contrast'],context_needed=d['context_needed'],visual_evidence=d['description'],limitations=d['note'],confidence=d['confidence'],review_status='auto_unverified',annotation_source='Codex native multimodal session',provider='OpenAI',model_identity='Current Codex session; exact deployed model ID not exposed',directly_observed=True,views_observed=['target','context_1.5x','full_ASI_boxed'],auxiliary_program_used=True,auxiliary_program_role='crop/resize/render/file organization/serialization only',qwen_used=False,other_visual_api_used=False,embedding_used=False,expert_verified=False,eligible_for_training=False)
  annotations.append(a)
  for bank,n in [('A',80),('B',32)]:
   verdict=expand(d[bank],n)
   for i in range(1,n+1):
    t=banks[bank][i-1];status=verdict[i]
    # Reasons are authored by Codex in grouped decisions, never calculated from labels/keywords.
    reason=d.get('reasons',{}).get(status,{'match':'The sentence\'s stated visible geometry or scene context is supported in the three inspected views.','partial':'Some stated shape or context is visible, but the complete winding, connection, number of structures or another qualifier is not established.','mismatch':'The complete stated geometry is contradicted by the inspected target or scene; compare the specific visible outline below with the sentence.','unknown':'Visibility, contamination, missing context or a nonvisual labeling clause prevents a defensible judgment of the complete statement.'}[status])
    pairs.append(dict(native_id=d['id'],region_id=r['region_id'],text_bank='v0.1'if bank=='A'else'v0.2',text_id=t['text_id'],description=t['description'],compatibility=status,reason=reason+' Observed: '+d['description']+' Limitation: '+d['note'],judgment_source='Codex native visual comparison; explicit per-image per-text decisions',provider='OpenAI',model_identity='Current Codex session; exact deployed model ID not exposed',directly_observed=True,auxiliary_program_used=True,auxiliary_program_role='file organization/explicit decision expansion/serialization only',qwen_used=False,other_visual_api_used=False,embedding_used=False,program_generated_judgment=False,review_status='auto_unverified',expert_verified=False,eligible_for_training=False))
 with(OUT/'codex_visual_descriptions.jsonl').open('w',encoding='utf-8')as f:
  for a in annotations:f.write(json.dumps(a,ensure_ascii=False)+'\n')
 csvsave('codex_native_vision_annotations.csv',[{k:json.dumps(v,ensure_ascii=False)if isinstance(v,(list,dict))else v for k,v in a.items()}for a in annotations]);csvsave('codex_image_text_compatibility.csv',pairs)
 pil=set(json.loads((OUT/'pilot_ids.json').read_text()));pending=[k for k in manifest if k not in {d['id']for d in decisions}]
 stats=dict(observed_regions=len(annotations),total_available=len(manifest),pending_regions=pending,pilot_complete=pil<={d['id']for d in decisions},direct_observation=True,external_visual_inference_calls=0,counts=dict(collections.Counter(l for a in annotations for l in a['morphology_labels'])),clear_spiral=sum(a['label_evidence'].get('spiral')=='clear'for a in annotations),compatibility_counts=dict(collections.Counter(p['compatibility']for p in pairs)),expert_approved_pairs=0)
 (OUT/'native_stats.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8')
 cards=[]
 for a in annotations:
  ident=a['native_id'];cards.append('<article><h2>'+ident+'</h2><div class="views">'+''.join('<div>'+name+'<img src="views/'+ident+'_'+name+'.png"></div>'for name in ['target','context','full'])+'</div><p>'+html.escape(a['visual_evidence'])+'</p><p>'+html.escape(json.dumps(a['label_evidence']))+'</p><p>'+html.escape(a['limitations'])+'</p><p>auto_unverified · Codex native session · no Qwen/API/Embedding</p></article>')
 (OUT/'codex_vision_review.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Codex原生视觉审查</title><style>body{font:16px system-ui;margin:30px;background:#eee}article{background:white;padding:20px;margin:20px 0}.views{display:grid;grid-template-columns:repeat(3,1fr);gap:15px}img{display:block;width:100%;height:300px;object-fit:contain;background:#111}</style><h1>Codex原生视觉：已观察'+str(len(annotations))+'个区域</h1><p>精确部署模型ID不可核实；全部为auto_unverified。灰度模糊不自动等于Diffuse，静态弯折不证明旋转。</p>'+''.join(cards)+'</html>',encoding='utf-8')
 (OUT/'native_vision_progress.md').write_text('实际直接观察区域：'+str(len(annotations))+'；图文比较：'+str(len(pairs))+'；剩余区域：'+str(len(pending))+'。全部auto_unverified。详见最终native_vision_annotation_report.md。',encoding='utf-8')
 print('Saved native observations',len(annotations),'explicit compatibility decisions',len(pairs),'pending',len(pending))
if __name__=='__main__':main()
