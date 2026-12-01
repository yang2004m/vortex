import requests,json,re,time,concurrent.futures,sys
from pathlib import Path
from bs4 import BeautifulSoup
ROOT=Path(__file__).parent; S=ROOT/'sources';S.mkdir(exist_ok=True)
def get(url,params=None):
 r=requests.get(url,params=params,timeout=35);r.raise_for_status();return r.json()
queries=['auroral spiral','auroral curls','auroral folds','auroral vortex all sky','smooth auroral arcs','multiple auroral arcs','diffuse aurora optical','auroral morphology classification all sky']
def search(q):
 out=[]
 for engine,url,params in [('crossref','https://api.crossref.org/works',{'query':q,'rows':18}),('openalex','https://api.openalex.org/works',{'search':q,'per-page':18})]:
  try:
   data=get(url,params);(S/(engine+'_'+re.sub(r'\W+','_',q)+'.json')).write_text(json.dumps(data,ensure_ascii=False),encoding='utf-8')
   for x in (data['message']['items'] if engine=='crossref' else data['results']):out.append((engine,q,x))
  except Exception as e: print(engine,q,str(e),flush=True)
 return out
records=[]
with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
 for v in ex.map(search,queries):records.extend(v)
merged={}
for engine,q,x in records:
 doi=(x.get('DOI') or x.get('doi') or '').lower().replace('https://doi.org/','')
 title=x.get('title','');title=title[0] if isinstance(title,list) else title
 if not re.search('auror',title,re.I) or re.search('saturn|jupiter|jovian|uranus',title,re.I):continue
 key=doi or re.sub(r'\W','',title.lower())
 d=merged.setdefault(key,{'doi':doi,'title':title,'engines':[],'queries':[]})
 d['engines']=list(set(d['engines']+[engine]));d['queries']=list(set(d['queries']+[q]));d[engine]=x
def verify(d):
 if d['doi']:
  try:
   x=get('https://api.crossref.org/works/'+d['doi'])['message'];d['verified_crossref']=x
   (S/('doi_'+re.sub(r'\W','_',d['doi'])+'.json')).write_text(json.dumps(x,ensure_ascii=False),encoding='utf-8')
  except Exception as e:d['verification_error']=str(e)
 return d
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex: merged=list(ex.map(verify,merged.values()))
(ROOT/'harvest.json').write_text(json.dumps(merged,ensure_ascii=False,indent=2),encoding='utf-8')
print('CANDIDATES',len(merged),'VERIFIED',sum('verified_crossref'in d for d in merged),flush=True)
for d in merged:
 x=d.get('verified_crossref',{});a=BeautifulSoup(x.get('abstract',''),'html.parser').get_text(' ',strip=True)
 if not a:
  inv=d.get('openalex',{}).get('abstract_inverted_index') or {};words={i:w for w,ii in inv.items() for i in ii};a=' '.join(words[i] for i in sorted(words))
 d['abstract_clean']=a
(ROOT/'harvest.json').write_text(json.dumps(merged,ensure_ascii=False,indent=2),encoding='utf-8')
