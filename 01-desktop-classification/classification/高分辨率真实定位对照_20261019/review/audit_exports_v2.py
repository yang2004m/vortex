"""Actual MiKTeX PDF font and multi-format artifact audit, no visual-pass claim."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from PIL import Image
import audit_results_v1 as a


def main():
    root=a.ROOT;directory=root/'reports/figures';review=root/'review'
    env=dict(os.environ);env['PATH']=os.pathsep.join(p for p in env['PATH'].split(os.pathsep) if Path(p).is_dir());env['PYTHONIOENCODING']='utf-8'
    fonts=Path(r'C:\Program Files\MiKTeX\miktex\bin\x64\pdffonts.exe')
    info=fonts.with_name('pdfinfo.exe')
    assert fonts.is_file() and info.is_file()
    log=review/'actual_pdffonts_v2.txt';assert not log.exists()
    dimensions={'paired_metrics':(7.2,3.3),'iou_tolerance':(7.2,3.7),'target_coverage':(7.2,6.3),
                **{f'case_{i}':(7.2,7.1) for i in range(1,5)}}
    records=[];logs=[]
    for name,(w,h) in dimensions.items():
        for suffix in ('.png','_grayscale.png'):
            p=directory/(name+suffix)
            with Image.open(p) as im:
                assert abs(im.width-w*300)<=1 and abs(im.height-h*300)<=1,(p,im.size)
                assert all(abs(x-300)<.02 for x in im.info['dpi'])
                assert suffix!='_grayscale.png' or im.mode=='L'
        pdf=directory/(name+'.pdf')
        font_result=subprocess.run([str(fonts),str(pdf)],capture_output=True,text=True,check=True,encoding='utf-8',errors='replace',env=env)
        logs += [name+'\n'+font_result.stdout+font_result.stderr]
        assert 'Type 3' not in font_result.stdout and 'Type3' not in font_result.stdout
        lines=[line for line in font_result.stdout.splitlines()[2:] if line.strip()]
        assert lines and all(re.search(r'\byes\s+yes\s+yes\b',line) for line in lines),font_result.stdout
        pdf_result=subprocess.run([str(info),str(pdf)],capture_output=True,text=True,check=True,encoding='utf-8',errors='replace',env=env)
        dimensions_match=re.search(r'Page size:\s+([\d.]+) x ([\d.]+) pts',pdf_result.stdout)
        assert dimensions_match,pdf_result.stdout
        width,height=map(float,dimensions_match.groups())
        assert abs(width/72-w)<.01 and abs(height/72-h)<.01
        svg=ET.parse(directory/(name+'.svg')).getroot()
        sw=float(svg.attrib['width'].removesuffix('pt'));sh=float(svg.attrib['height'].removesuffix('pt'))
        assert abs(sw/72-w)<.01 and abs(sh/72-h)<.01
        ns={'s':'http://www.w3.org/2000/svg'}
        assert svg.findall('.//s:text',ns),'SVG must preserve editable text'
        images=svg.findall('.//s:image',ns)
        assert name.startswith('case_') or not images,'Quantitative charts must remain vector'
        records.append(dict(figure=name,width_inches=w,height_inches=h,pdf_fonts_actual=font_result.stdout,tool_stderr_preserved=font_result.stderr,
                            svg_embedded_source_photo_count=len(images),actual_visual_review=False))
    log.write_bytes(('\n\n'.join(logs)).encode('utf-8'))
    skill=Path(r'C:\Users\DeepLearningGroup\.codex\skills\math-modeling\tools\figure\scripts\check_figure.py')
    env['PATH']=str(fonts.parent)+os.pathsep+env['PATH']
    strict=subprocess.run([sys.executable,'-B',str(skill),str(directory),'--strict','--min-dpi','300'],
                          capture_output=True,text=True,encoding='utf-8',env=env)
    (review/'strict_figure_audit_v2.txt').write_bytes((strict.stdout+'\n'+strict.stderr).encode('utf-8'))
    assert strict.returncode==0,(strict.returncode,strict.stdout,strict.stderr)
    result=dict(status='PASS_EXPORTS_AND_ACTUAL_FONTS',figures=7,color_gray_pngs=14,pdfs=7,svgs=7,
                records=records,strict_exit_code=strict.returncode,pdffonts_executable=str(fonts),
                no_Type3=True,actual_visual_review=False,cache_warning_note='MiKTeX cache rename permission warnings may remain; preserve stderr. Require actual exit0 and complete embedded TrueType table for each PDF.',
                files=[a.entry(p) for p in sorted(directory.iterdir()) if p.is_file()],
                photograph_raster_exception='Case plates embed their source photos in SVG/PDF; annotation geometry/text remains vector.')
    a.write_json(review/'export_audit_v2.json',result)
    print(json.dumps(dict(status=result['status'],figures=7,actual_pdffonts=True)),flush=True)


if __name__=='__main__':main()
