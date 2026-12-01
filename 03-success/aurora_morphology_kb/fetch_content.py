import json,requests,re,concurrent.futures
from pathlib import Path
from bs4 import BeautifulSoup
R=Path(__file__).parent; ds=json.loads((R/'harvest.json').read_text(encoding='utf-8'))
extras=['10.1029/2023ja031400','10.1029/2024jh000292','10.5194/gi-9-267-2020','10.5194/angeo-42-103-2024','10.1002/2013ja019631']
for doi in extras:
 if any(d['doi']==doi for d in ds):continue
 try:
  x=requests.get('https://api.crossref.org/works/'+doi,timeout=30).json()['message']
  ds.append(dict(doi=doi,title=x['title'][0],engines=['crossref'],queries=['citation tracking'],verified_crossref=x,abstract_clean=BeautifulSoup(x.get('abstract',''),'html.parser').get_text(' ',strip=True)))
 except Exception as e:print(doi,str(e))
urls={'10.1029/2023ja031400':'https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2023JA031400','10.1029/2023gl107889':'https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2023GL107889','10.1029/2024jh000292':'https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2024JH000292','10.5194/gi-9-267-2020':'https://gi.copernicus.org/articles/9/267/2020/gi-9-267-2020.html','10.5194/angeo-42-103-2024':'https://angeo.copernicus.org/articles/42/103/2024/angeo-42-103-2024.html','10.5194/angeo-27-4317-2009':'https://angeo.copernicus.org/articles/27/4317/2009/angeo-27-4317-2009.html'}
def fetch(d):
 if d['doi'] not in urls:return d
 url=urls[d['doi']];d['content_url']=url
 try:
  r=requests.get(url,timeout=40);d['http_status']=r.status_code
  if r.status_code==200:
   soup=BeautifulSoup(r.content,'html.parser')
   for el in soup(['script','style','nav']):el.decompose()
   txt=soup.get_text(' ',strip=True); name=re.sub(r'\W','_',d['doi'])+'.txt';(R/'sources'/name).write_text(txt,encoding='utf-8');d['content_path']='sources/'+name
   d['full_text_retrieved']=len(txt)>15000 and bool(re.search('Introduction|1 Introduction',txt))
 except Exception as e:d['content_error']=str(e)
 return d
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:ds=list(ex.map(fetch,ds))
(R/'harvest.json').write_text(json.dumps(ds,ensure_ascii=False,indent=2),encoding='utf-8')
for d in ds:
 if d['doi'] in urls:print(d['doi'],d.get('http_status'),d.get('full_text_retrieved'),d.get('content_path'))
