import json
import re
import unicodedata
from pathlib import Path
from collections import Counter, defaultdict

root = Path(__file__).resolve().parent
out = root.parent / 'aurora_literature_20261118'
papers = json.loads((root / 'aurora_reading_verified_20261118.json').read_text(encoding='utf-8'))
crossref = json.loads((root / 'aurora_crossref_nov18.json').read_text(encoding='utf-8'))
raw_queries = json.loads((root / 'aurora_nov18_dual.json').read_text(encoding='utf-8'))
crossref['D6'] = dict(authors=['N. Partamies','B. Dol','V. Teissier','L. Juusola','M. Syrjäsuo','H. Mulders'], journal='Annales Geophysicae', volume='42', pages='103–115')

def norm(s):
    return ''.join(c for c in unicodedata.normalize('NFKD', s).lower() if c.isalnum())

def bibescape(s):
    return re.sub(r'([&_#%])', r'\\\1', str(s))

oa_titles = set()
query_info = []
for q in raw_queries:
    raw = q['stdout']
    result = json.loads(raw[raw.index('{'):])
    oa_titles.update(norm(x['title']) for x in result['openalex_only'] + result['cross_validated'])
    query_info.append(dict(query=q['query'], http_429_in_log='HTTP 429' in raw, **result['stats']))

sections = defaultdict(list)
kind = {'arXiv260519792': 'CVPR 2026（作者列明录用）', 'arXiv260223906': 'NeurIPS 2026（作者列明录用）'}
bib = []
for p in papers:
    p['sources'] = [p.pop('source')]
    if norm(p['title']) in oa_titles:
        p['sources'].append('OpenAlex 主题检索')
    p['cross_validated'] = False
    published = p['key'].startswith('D')
    if published:
        meta = crossref[p['key']]
        assert len(meta.get('authors', [])) >= 2
        if 'title' in meta:
            assert norm(meta['title']) == norm(p['title'])
        p['authors'] = meta['authors']
        p['sources'].append('出版社引文' if p['key']=='D6' else 'Crossref DOI 元数据')
        p['edition'] = p['version']
    else:
        p['edition'] = p['version']
        if p['key'] in kind:
            p['edition'] += ' · ' + kind[p['key']]
    sections[p['group']].append(p)
    fields = [('title', '{' + bibescape(p['title']) + '}'), ('author', bibescape(' and '.join(p['authors']))), ('year', str(p['year']))]
    if published:
        fields.append(('journal', bibescape(meta['journal'])))
        fields += [(k, bibescape(meta[k]).replace('–','--')) for k in ('volume','number','pages') if meta.get(k)]
    else:
        fields += [('archivePrefix', 'arXiv'), ('eprint', p['url'].rsplit('/',1)[-1])]
    fields += [('doi', p['doi']), ('url', p['url'])]
    bib.append('@' + ('article' if published else 'misc') + '{Aurora' + p['key'] + ',\n' + ',\n'.join(f'  {k} = {{{v}}}' for k, v in fields) + '\n}')

n_recent = sum(p['year']==2026 for p in papers)
pref = ['极光观测与定位','内部机制','关系与难负例','反事实与忠实性','嵌入与重排','区域定位']
groups = [g for g in pref if g in sections] + [g for g in sections if g not in pref]
md = ['# 极光涡旋定位研究的 42 篇论文','',
      f'截至 2026 年 11 月 18 日。共 {len(papers)} 篇，按所列版本年份计，其中 {n_recent} 篇为 2026 年。预印本记录使用首次提交年份，期刊记录使用所列版本年份。“对本项目的用法”是针对现有实验的建议。','',
      '**建议先读四篇**。从同领域的涡旋检测出发，再读区分定位与分类的机制研究、图文相似度对错误关系的响应，以及 Qwen 官方对 Embedding 和 Reranker 的区分。[极光涡旋检测](https://doi.org/10.1109/LGRS.2024.3494815) · [定位机制](https://arxiv.org/abs/2605.19792) · [错误关系与相似度](https://arxiv.org/abs/2602.23906) · [Qwen 嵌入与重排](https://arxiv.org/abs/2601.04720)','',
      '八组主题查询同时调用 OpenAlex 与 AnySearch。五组遇到 HTTP 429，AnySearch 未返回可用记录，双引擎匹配为 0。后续用作者的 arXiv 页面、期刊页面、DOI 及 Crossref 元数据补查。直接相关的 IEEE 涡旋检测研究核对到了正式书目，本次未取得正文。条目包含方法先例、领域对照和近年预印本，未逐篇全文复核。','',
      '[实验设计](研究方案.md) · [Zotero / BibTeX 书目](references.bib) · [逐条来源及检索状态](papers.json)']
i=0
for g in groups:
    values=sorted(sections[g], key=lambda p:(p['priority'] != '优先', p['key'] != 'D1', -p['year'], p['title']))
    md += ['', f'## {g}（{len(values)} 篇）', '', '| 序号 | 论文及版本 | 对本项目的用法 |','|---:|---|---|']
    for p in values:
        i+=1
        who = p['authors'][0] + (' 等' if len(p['authors'])>1 else '')
        note = p['note'].replace('；','。')
        md.append(f"| {i} | [{p['title']}]({p['url']})<br>{who}，{p['year']}。{p['edition']} | {note} |")
assert i==len(papers)==len({p['doi'].lower() for p in papers})==42
assert all(n for p in papers for n in p['authors'])
(out/'论文索引.md').write_text('\n'.join(md)+'\n',encoding='utf-8')
(out/'references.bib').write_text('\n\n'.join(bib)+'\n',encoding='utf-8')
(out/'papers.json').write_text(json.dumps(dict(as_of='2026-11-18', counts=dict(total=len(papers), year_2026=n_recent, themes=dict(Counter(p['group'] for p in papers))), cross_validated_definition='仅指 OpenAlex 与 AnySearch 的双源匹配', queries=query_info, papers=papers),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print('records',len(papers),'recent',n_recent,'groups',len(sections),'BibTeX',len(bib))
