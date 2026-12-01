"""Read-only export/source audit plus real pdffonts and strict skill CLIs."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
REVIEW=ROOT/'review'
SKILL=Path(r'C:\Users\DeepLearningGroup\.codex\skills\math-modeling')
PDFFONTS=Path(r'C:\Program Files\MiKTeX\miktex\bin\x64\pdffonts.exe')

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''): h.update(block)
    return h.hexdigest()

def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def main():
    manifest=read(ROOT/'reports/figure_manifest.json')
    expected={'raw':3,'process':3,'result':3,'flow':1,'case':6}
    assert dict(Counter(x['category'] for x in manifest['figures']))==expected
    assert manifest['pending']==[], manifest['pending']
    failures=[]; checked=[]; pdf_results=[]; export_paths=[]
    def check_file(row):
        path=Path(row['path']); actual=sha(path)
        if actual!=row['sha256']: failures.append('SHA mismatch: '+str(path))
        checked.append({'path':str(path),'sha256':actual})
    fonts_dir=REVIEW/'p2_pdf_fonts'; fonts_dir.mkdir(exist_ok=True)
    for fig in manifest['figures']:
        stem=fig['stem']
        assert not fig['layout_issues'], (stem,fig['layout_issues'])
        check_file({'path':fig['source_csv'],'sha256':fig['source_csv_sha256']})
        for row in fig['source_files']: check_file(row)
        for row in fig['files']:
            check_file(row); path=Path(row['path']); export_paths.append(str(path))
            if path.suffix=='.png':
                with Image.open(path) as im:
                    assert list(im.size)==fig['png_dimensions'], stem
                    assert all(abs(float(d)-fig['dpi'])<1 for d in im.info['dpi']), stem
                    im.verify()
            elif path.suffix=='.svg':
                tree=ET.parse(path)
                assert list(tree.iter('{http://www.w3.org/2000/svg}text')), 'SVG text not editable: '+stem
            elif path.suffix=='.pdf':
                process=subprocess.run([str(PDFFONTS),str(path)],capture_output=True,text=True,encoding='utf-8',errors='replace')
                log=fonts_dir/(stem+'.txt'); log.write_text(process.stdout+'\nSTDERR\n'+process.stderr,encoding='utf-8')
                lines=process.stdout.splitlines()[2:]
                rows=[line for line in lines if line.strip()]
                ok=(process.returncode==0 and bool(rows) and 'Type 3' not in process.stdout
                    and all(re.search(r'(?:CID\s+TrueType|TrueType)\s+\S+\s+yes\s+',line) for line in rows))
                pdf_results.append({'pdf':str(path),'sha256':sha(path),'returncode':process.returncode,
                    'embedded_truetype_no_type3':bool(ok),'font_rows':rows,'log':str(log),'log_sha256':sha(log)})
                if not ok: failures.append('Actual pdffonts failed: '+stem)
        for kind in ['color','grayscale']:
            check_file({'path':fig[kind+'_preview'],'sha256':fig[kind+'_preview_sha256']})
            with Image.open(fig[kind+'_preview']) as im: im.verify()
    report_manifest=read(ROOT/'reports/report_source_manifest.json')
    check_file({'path':report_manifest['report'],'sha256':report_manifest['report_sha256']})
    for key in ['tables','input_sources']:
        for row in report_manifest[key]: check_file(row)
    commands=[
        ('p2_check_figure.log',[sys.executable,'-B',str(SKILL/'tools/figure/scripts/check_figure.py'),*export_paths,'--strict']),
        ('p2_figure_audit.log',[sys.executable,'-B',str(SKILL/'references/roles/编程手/scripts/figure_audit.py'),str(ROOT/'figures'),'--questions','q1','--strict'])]
    cli_results=[]
    env=dict(os.environ,PYTHONIOENCODING='utf-8',PYTHONDONTWRITEBYTECODE='1')
    for name,command in commands:
        log=REVIEW/name
        with log.open('wb') as stream: process=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,env=env)
        cli_results.append({'command':command,'returncode':process.returncode,'log':str(log),'log_sha256':sha(log)})
        if process.returncode: failures.append('Strict skill audit failed: '+name)
    result={'status':'PASS' if not failures else 'FAIL','at':datetime.now(timezone.utc).isoformat(),
        'script_sha256':sha(__file__),'figure_manifest_sha256':sha(ROOT/'reports/figure_manifest.json'),
        'logical_counts':expected,'exports':len(export_paths),'preview_views':32,'checked_files':checked,
        'actual_pdf_fonts':pdf_results,'strict_skill_audits':cli_results,'failures':failures,
        'actual_visual_review':'separate direct-view evidence required; this program cannot substitute for it'}
    (REVIEW/'p2_artifact_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'status':result['status'],'exports':len(export_paths),'pdfs':len(pdf_results),'failures':failures},ensure_ascii=False))
    return 0 if not failures else 1

if __name__=='__main__': sys.exit(main())
