from pathlib import Path
import collections, hashlib, json, re, sys
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/'354图_105模型综合评估_20261106/tool_deps'))
from pypdf import PdfReader
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    m=json.loads((R/'manuscript_manifest.json').read_text(encoding='utf-8'))
    E=json.loads((R/'evidence_snapshot.json').read_text(encoding='utf-8'))
    for key,row in E['input_files'].items():assert sha(row['path'])==row['sha256'],key
    for key,row in m['figure_bindings'].items():assert sha(R/key)==row['sha256']==sha(row['source'])
    checks={}
    for lang in ['zh','en']:
        p=R/f'paper_{lang}.tex';s=p.read_text(encoding='utf-8');log=(R/f'build/paper_{lang}.log').read_text(encoding='utf-8',errors='replace')
        assert not re.search(r'Overfull|Underfull|Missing character|undefined references|Citation .* undefined|Reference .* undefined|Rerun to get|Label\(s\) may have changed',log),lang
        assert not any(ord(c)<32 and c not in '\n\r\t' for c in s)
        labels=re.findall(r'\\label\{([^}]+)\}',s);assert len(labels)==len(set(labels))
        refs=re.findall(r'\\(?:eqref|ref)\{([^}]+)\}',s);assert set(refs)<=set(labels)
        cites=[k for g in re.findall(r'\\cite\{([^}]+)\}',s) for k in g.split(',')];bib=re.findall(r'\\bibitem\{([^}]+)\}',s);assert set(cites)==set(bib)
        for path in re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}',s):assert (R/path).is_file(),path
        reader=PdfReader(R/f'paper_{lang}.pdf');texts=[page.extract_text() or '' for page in reader.pages];assert all(len(t.strip())>25 for t in texts)
        assert '??' not in '\n'.join(texts)
        fonts=set();no_embed=[]
        def check_resources(res):
            if not res:return
            res=res.get_object()
            for ref in res.get('/Font',{}).values():
                f=ref.get_object();name=str(f.get('/BaseFont'));fonts.add(name)
                assert f.get('/Subtype')!='/Type3',name
                ds=[v.get_object() for v in f['/DescendantFonts']] if '/DescendantFonts' in f else [f]
                for d in ds:
                    fd=d.get('/FontDescriptor');fd=fd.get_object() if fd else {}
                    if not any(k in fd for k in ['/FontFile','/FontFile2','/FontFile3']):no_embed.append(name)
            for ref in res.get('/XObject',{}).values():
                o=ref.get_object()
                if o.get('/Subtype')=='/Form':check_resources(o.get('/Resources'))
        for page in reader.pages:check_resources(page.get('/Resources'))
        assert not no_embed,no_embed
        blocks=[]
        for i,t in enumerate(texts,1):
            for word in (['完整B11架构','分类与定位性能','全部配置','合成诊断','参考文献'] if lang=='zh' else ['Full B11 architecture','Classification and localization of','Complete Prespecified','Synthetic Diagnostics','References']):
                if word in t:blocks.append(dict(page=i,anchor=word))
        checks[lang]=dict(pages=len(reader.pages),source_sha256=sha(p),pdf_sha256=sha(R/f'paper_{lang}.pdf'),labels=len(labels),references=len(set(refs)),citations=len(bib),figures=len(re.findall(r'\\begin\{figure\}',s)),tables=len(re.findall(r'\\caption\{',s))-len(re.findall(r'\\begin\{figure\}',s)),embedded_fonts=sorted(fonts),equation_labels=len([x for x in labels if x.startswith('eq:')]),page_anchors=blocks,environment_warnings=[x.strip() for x in re.findall(r'LaTeX Warning: You have requested release[^\n]*\n[^\n]*',log)],page_text_characters=[len(t) for t in texts])
        (R/f'build/extracted_{lang}.txt').write_text('\n\n'.join(f'PAGE {i+1}\n{t}' for i,t in enumerate(texts)),encoding='utf-8')
    (R/'document_audit.json').write_text(json.dumps(dict(status='PASS',documents=checks,input_sources_verified=len(E['input_files']),new_optimization=0,new_inference=0,environment_note='Installed CTEX/xeCJK request2026/06/01 while installed LaTeX kernel is2025/11/01; compilation exits0, no unresolved references, missing glyphs or box-layout warnings. No packages updated.'),ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:{x:v for x,v in r.items() if x in ['pages','labels','citations','figures','tables','equation_labels','page_anchors']} for k,r in checks.items()},ensure_ascii=False))
if __name__=='__main__':main()
