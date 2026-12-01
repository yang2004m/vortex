import csv,json,re,hashlib,collections,itertools
from pathlib import Path
from difflib import SequenceMatcher
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
R=Path(__file__).parent
ds=json.loads((R/'harvest.json').read_text(encoding='utf-8'))
def write(name,rows,fields=None):
 if not rows:return
 with (R/name).open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)
def dump(name,obj): (R/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
selected=[0,2,3,4,5,8,9,15,16,18,34,35,43,46,52,85,87,89,101,124,129,133,134,136,141,158,159,163,164,165,166,167,168]
selected=sorted(set(selected+[i for i,d in enumerate(ds) if d['doi']=='10.1029/2023ja031400']))
lit=[];audit=[]
for i,d in enumerate(ds):
 d['paper_id']=f'P{i+1:03d}'; x=d.get('verified_crossref',{});o=d.get('openalex',{})
 title=x.get('title',[d['title']])[0]; authors='; '.join(' '.join([a.get('given',''),a.get('family','')]).strip() for a in x.get('author',[])) or '; '.join(a['author']['display_name'] for a in o.get('authorships',[]))
 date=x.get('published',x.get('issued',{})).get('date-parts',[[]])[0];year=date[0] if date else o.get('publication_year','')
 score=round(min(1,0.35+0.10*sum(k in (title+' '+d['abstract_clean']).lower() for k in ['spiral','curl','fold','all-sky','morpholog','optical'])),2)
 match=SequenceMatcher(None,re.sub(r'\W','',title.lower()),re.sub(r'\W','',o.get('title',title).lower())).ratio()
 status='crossref_record_retrieved' if x else 'unverified'
 if x and o and match>.94:status='crossref_openalex_title_matched'
 abstract=d['abstract_clean'];ob='ASI explicitly mentioned' if re.search(r'all.sky|\bASI\b|\bASC\b',abstract,re.I) else ('optical imaging mentioned; ASI unconfirmed' if re.search('optical|imag|camera',abstract,re.I) else 'unknown')
 lit.append(dict(paper_id=d['paper_id'],title=title,authors=authors,year=year,journal='; '.join(x.get('container-title',[])) or (o.get('primary_location',{}).get('source') or {}).get('display_name',''),doi=d['doi'],url='https://doi.org/'+d['doi'] if d['doi'] else o.get('id',''),abstract=abstract,observation_type=ob,morphology_keywords=';'.join(k for k in ['spiral','curl','fold','arc','diffuse','vortex'] if k in (title+' '+abstract).lower()),relevance_score=score,full_text_available=bool(d.get('full_text_retrieved')),verification_status=status))
 audit.append(dict(paper_id=d['paper_id'],screening='selected_for_content_screening' if i in selected else 'candidate_only',engines=';'.join(d['engines']),queries=';'.join(d['queries']),title_similarity=round(match,4) if o and x else '',crossref_year=year,openalex_year=o.get('publication_year',''),first_author_crossref=authors.split(';')[0],first_author_openalex=(o.get('authorships') or [{}])[0].get('author',{}).get('display_name',''),content_path=d.get('content_path',''),content_http_status=d.get('http_status',''),manual_review=bool(not x or (o and (match<.94 or o.get('publication_year')!=year)))))
write('aurora_literature.csv',lit);write('literature_screening_audit.csv',audit);write('selected_literature.csv',[lit[i] for i in selected])
bydoi={d['doi']:d for d in ds}; knowledge=[]
def add(doi,sub,quote,obs,temp='',physical='',section='Abstract',location='',etype='abstract_excerpt',review=False):
 d=bydoi[doi];kid=f'K{len(knowledge)+1:03d}'
 knowledge.append(dict(knowledge_id=kid,paper_id=d['paper_id'],morphology_type=sub,original_evidence=quote,source_section=section,source_location=location or ('https://doi.org/'+doi+'#abstract'),observable_features=obs,temporal_features=temp,physical_interpretations=physical,evidence_type=etype,confidence='high' if not review else 'moderate',needs_manual_review=review));return kid
spiral=add('10.1029/2001ja900093','V1','Auroral spirals are the largest vortex structures that appear in auroral arcs.','Vortex-like spiral forms embedded in auroral arcs.','Winding motion examined in a subset of time-resolved events.','FAC-sheet interpretation discussed; not inferable from a still image.')
curl=add('10.1029/2023ja031400','V2','Curls are small-scale (<10 km) vortices embedded in auroral arcs','Localized vortical deformations embedded in arcs; scale is not a single-frame pixel criterion.',section='Introduction',location='https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2023JA031400 ; Introduction paragraph comparing spirals, curls and folds',etype='publisher_full_text_excerpt')
fold=add('10.1029/2023ja031400','V3','folds are distorted arcs with an intermediate scale size','Distorted auroral arcs; binary fold assignment needs an operational convention.',section='Introduction',location='https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2023JA031400 ; same comparison paragraph',etype='publisher_full_text_excerpt',review=True)
meso=add('10.1029/2023gl107889','V2','We find these curls are fine structures in the poleward boundary of multiple arcs.','Fine curl structures at a multiple-arc boundary; multiple arcs can contain curls.','Azimuthal propagation reported.','ULF-wave connection proposed from multi-instrument observations.')
arc=add('10.1029/2024jh000292','N1/N2','Showing one or multiple bands of aurora that stretch across the field-of-view','One or multiple extended bands; sharply defined edges in the classification definition.',section='2.2 / OATH class definitions',location='https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2024JH000292 ; Arc bullet',etype='publisher_full_text_excerpt')
diff=add('10.1029/2024jh000292','N3','Large patches of aurora, typically with fuzzy edges.','Large diffuse patches with fuzzy boundaries; absence of a vortex is an additional experiment-specific restriction.',section='2.2 / OATH class definitions',location='https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2024JH000292 ; Diffuse bullet',etype='publisher_full_text_excerpt')
patch=add('10.1002/2015ja021699','N3','The structured DDAs mainly show patchy, stripy, and irregular forms','Diffuse aurora may be patchy, stripy or irregular; it is not necessarily spatially homogeneous.','Pulsation and drifting are time-series properties.','Possible precipitation and cold-plasma interpretations are discussed.')
hook=add('10.1029/2024ja032413','boundary','a sequence of hook‐like structures','Hook-like structures occur in an observed spiral-formation sequence; an isolated hook need not prove a full spiral.','Hook extension and turning precede spiral-arm formation.','Constructive magnetic-fracture interpretation proposed.')
parents={'V1':spiral,'V2':curl,'V3':fold,'N1':arc,'N2':arc,'N3':diff,'H':arc}
# Additional independent evidence records: excerpts are copied from cached metadata, never fabricated body text.
for idx in selected:
 d=ds[idx]
 if any(k['paper_id']==d['paper_id'] for k in knowledge) or not d['abstract_clean']:continue
 a=d['abstract_clean'];sentences=re.split(r'(?<=[.!?])\s+',a)
 s=next((s for s in sentences if re.search('spiral|curl|fold|arc.like|patch|stripe|optical|morpholog',s,re.I)),sentences[0])
 quote=' '.join(s.split()[:22])
 add(d['doi'],'context',quote,'Context-only evidence; no fine geometric claim or binary label extracted from this short excerpt.',section='Abstract (metadata record)',etype='abstract_context_excerpt',review=True)
write('aurora_morphology_knowledge.csv',knowledge)
write('aurora_temporal_knowledge.csv',[{k:r[k] for k in ['knowledge_id','paper_id','temporal_features']} for r in knowledge if r['temporal_features']])
write('aurora_physical_knowledge.csv',[{k:r[k] for k in ['knowledge_id','paper_id','physical_interpretations']} for r in knowledge if r['physical_interpretations']])
designed=json.loads((R/'descriptions.json').read_text(encoding='utf-8'));texts=[]
def text(sub,desc,typ,parent,review=True,verified=False):
 k=next(k for k in knowledge if k['knowledge_id']==parent)
 texts.append(dict(text_id=f'T{len(texts)+1:03d}',class_label='ambiguous' if sub=='V3' else ('Vortex' if sub.startswith('V') else 'Non-Vortex'),morphology_subtype=sub,description=desc,source_type=typ,source_paper_id=k['paper_id'],parent_knowledge_id=parent,feature_tags=';'.join(t for t in ['spiral','curl','fold','smooth','parallel','diffuse','patch','wavy','overlap','brightness','boundary'] if t in desc.lower()),is_hard_negative=sub=='H',is_ambiguous=sub=='V3',confidence='moderate' if review else 'high',verified=verified,needs_manual_review=review))
for sub,descs in designed.items():
 for desc in descs:text(sub,desc,'D',parents[sub])
derived=[('V1',spiral,'Auroral spirals are vortex-shaped structures within auroral arcs, with a winding geometry that distinguishes them from simply elongated luminous bands.'),('V1',spiral,'An auroral arc contains a recognizable spiral form, with the visible luminous structure winding around a localized region of the image.'),('V2',curl,'A localized vortex-like distortion is embedded within an auroral arc, producing a curled segment in an otherwise elongated luminous structure.'),('V2',meso,'Fine curled structures occur along the boundary of a display containing multiple auroral arcs, rather than replacing the entire arc arrangement.'),('V3',fold,'An auroral fold is a distorted arc whose visible deformation requires a separate decision about whether sufficient winding supports a vortical label.'),('N1',arc,'The auroral emission forms a well-defined elongated band extending across the visible field, with sharply outlined edges characteristic of an arc.'),('N2',arc,'Multiple auroral bands extend across the observed field, with distinct outlines identifying the individual arcs within the same image.'),('N3',diff,'The auroral emission appears as a large patch with fuzzy edges, giving the luminous region a diffuse rather than sharply bounded appearance.'),('N3',patch,'Structured diffuse aurora can appear in patchy, stripy, or irregular forms, so diffuse emission need not be uniformly featureless across an image.'),('N3',diff,'A broad patch of auroral light has indistinct margins, with its fuzzy boundary providing a spatial cue for diffuse morphology.')]
for sub,parent,desc in derived:text(sub,desc,'B',parent,review=sub=='V3',verified=sub!='V3')
# B records that establish a morphology but do not establish absence of mixed vortical content remain conditional candidates.
for t in texts:
 if t['source_type']=='B' and t['morphology_subtype'] in ['N1','N2','N3']:
  t['needs_manual_review']=True;t['confidence']='moderate';t['verified']=False
write('aurora_embedding_texts.csv',texts)
with (R/'aurora_embedding_texts.jsonl').open('w',encoding='utf-8') as f:
 for t in texts:f.write(json.dumps(t,ensure_ascii=False)+'\n')
minimal=[]
for label in ['Vortex','Non-Vortex']:
 pool=[t for t in texts if t['class_label']==label and not t['is_hard_negative']]
 # Round-robin across subtypes prevents a first-subtype-only baseline.
 groups=[[t for t in pool if t['morphology_subtype']==s] for s in sorted(set(t['morphology_subtype'] for t in pool))]
 for row in itertools.zip_longest(*groups):
  for t in row:
   if t and sum(x['class_label']==label for x in minimal)<10:minimal.append(t)
write('dataset_A_minimal.csv',minimal);write('dataset_B_literature_grounded.csv',[t for t in texts if t['source_type']=='B']);write('dataset_C_full.csv',texts)
safe=[t for t in texts if t['verified'] and not t['needs_manual_review'] and not t['is_ambiguous']]
write('dataset_verified_only.csv',safe)
norm=lambda s:re.sub(r'\W+',' ',s.lower()).strip()
exact=len(texts)-len(set(norm(t['description']) for t in texts))
mat=TfidfVectorizer(ngram_range=(1,2),stop_words='english').fit_transform(t['description'] for t in texts);sim=cosine_similarity(mat)
pairs=[]
for i,j in itertools.combinations(range(len(texts)),2):
 if sim[i,j]>=.15:pairs.append(dict(text_id_1=texts[i]['text_id'],text_id_2=texts[j]['text_id'],tfidf_cosine=round(float(sim[i,j]),4),different_labels=texts[i]['class_label']!=texts[j]['class_label'],decision='review_shared_geometry_not_automatic_deletion'))
if pairs:write('near_duplicate_review.csv',pairs)
else:(R/'near_duplicate_review.csv').write_text('text_id_1,text_id_2,tfidf_cosine,different_labels,decision\n',encoding='utf-8')
badwords=[t['text_id'] for t in texts if not 15<=len(t['description'].split())<=50]
assert not exact and not badwords,(exact,badwords)
assert all(t['parent_knowledge_id'] in {k['knowledge_id'] for k in knowledge} for t in texts)
assert all(not t['is_hard_negative'] or t['class_label']=='Non-Vortex' for t in texts)
assert all(t['class_label']=='ambiguous' for t in texts if t['morphology_subtype']=='V3')
assert list(csv.DictReader((R/'aurora_embedding_texts.csv').open(encoding='utf-8')))[0]['description']==texts[0]['description']
stats=dict(candidate_papers=len(ds),selected_papers=len(selected),crossref_records=sum(bool(d.get('verified_crossref')) for d in ds),full_text_locally_retrieved=sum(bool(d.get('full_text_retrieved')) for d in ds),knowledge_records=len(knowledge),independent_evidence_papers=len(set(k['paper_id'] for k in knowledge)),texts=len(texts),classes=dict(collections.Counter(t['class_label'] for t in texts)),subtypes=dict(collections.Counter(t['morphology_subtype'] for t in texts)),source_types=dict(collections.Counter(t['source_type'] for t in texts)),manual_review_texts=sum(t['needs_manual_review'] for t in texts),verified_only=len(safe),exact_duplicates=exact,near_duplicate_pairs=len(pairs),years=dict(sorted(collections.Counter(str(r['year']) for r in lit).items())),word_count_range=[min(len(t['description'].split()) for t in texts),max(len(t['description'].split()) for t in texts)])
dump('build_stats.json',stats);print(json.dumps(stats,ensure_ascii=False,indent=2))
