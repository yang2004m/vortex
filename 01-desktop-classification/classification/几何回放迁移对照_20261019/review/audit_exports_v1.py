"""Actual strict figure-file and MiKTeX pdffonts audit; no inferred font pass."""
from __future__ import annotations
import json
import os
from pathlib import Path
import re
import subprocess
import sys

sys.dont_write_bytecode=True
ROOT=Path(__file__).absolute().parent.parent
sys.path.insert(0,str(ROOT/'code'))
import replay_experiment as x
from PIL import Image


def main():
    directory=ROOT/'reports/figures'
    layout=x.read(ROOT/'review/figure_layout_audit.json')
    assert layout['status']=='PASS'
    files=sorted(directory.glob('*'))
    assert len(files)==28 and len(list(directory.glob('*.pdf')))==7 and len(list(directory.glob('*.svg')))==7 and len(list(directory.glob('*.png')))==14
    for item in layout['exports']:x.verify_entry(item)
    checks=[]
    exe=Path('C:/Program Files/MiKTeX/miktex/bin/x64/pdffonts.exe')
    assert exe.is_file()
    for pdf in sorted(directory.glob('*.pdf')):
        completed=subprocess.run([str(exe),str(pdf)],capture_output=True,text=True,encoding='utf-8',errors='replace',check=False)
        assert completed.returncode==0,(pdf,completed.stderr)
        report=completed.stdout
        assert 'TrueType' in report and re.search(r'Type\s*3',report,re.I) is None
        lines=[line for line in report.splitlines()[2:] if line.strip()]
        assert lines
        for line in lines:
            # The output is column-aligned; accept the embedding/subsetting columns
            # only when all font rows actually report embedded=yes.
            assert re.search(r'\s+yes\s+(?:yes|no)\s+(?:yes|no)\s+\d+\s+\d+\s*$',line),line
        target=ROOT/'review/font_reports'/(pdf.stem+'.txt')
        target.parent.mkdir(exist_ok=True);target.write_text(report,encoding='utf-8')
        checks.append(dict(pdf=x.entry(pdf),font_report=x.entry(target),font_rows=len(lines),type3=False,embedded=True))
    checker=Path('C:/Users/DeepLearningGroup/.codex/skills/math-modeling/tools/figure/scripts/check_figure.py')
    env=os.environ.copy();env['PYTHONIOENCODING']='utf-8';env['PATH']=str(exe.parent)+';'+env.get('PATH','')
    result=subprocess.run([sys.executable,'-B',str(checker),*[str(p) for p in files],'--min-dpi','300','--strict'],
                          capture_output=True,text=True,encoding='utf-8',errors='replace',env=env,check=False)
    (ROOT/'review/strict_figure_audit.log').write_text(result.stdout+'\n'+result.stderr,encoding='utf-8')
    assert result.returncode==0,result.stdout+result.stderr
    pngs=[]
    for path in directory.glob('*.png'):
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            assert im.width>=2000 and im.height>=950
            pngs.append(dict(file=x.entry(path),width=im.width,height=im.height,mode=im.mode,dpi=im.info.get('dpi')))
    x.atomic_json(ROOT/'review/export_audit.json',dict(status='PASS',completed_utc=x.utc_now(),exports=28,figures=7,color_and_gray_views=14,
                   actual_pdffonts_executable=x.entry(exe),font_checks=checks,strict_check_exit=result.returncode,strict_check_log=x.entry(ROOT/'review/strict_figure_audit.log'),
                   pngs=pngs,all_files=[x.entry(p) for p in files],source_sha256=x.sha256(__file__),actual_visual_review_pending=True))
    print(json.dumps(dict(status='PASS',actual_fonts_checked=7,files_checked=28),ensure_ascii=False))


if __name__=='__main__':main()
