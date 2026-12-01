"""Per-file export audit with actual MiKTeX pdffonts/pdfinfo, no visual claim."""
import sys,os,re,subprocess,xml.etree.ElementTree as ET
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).absolute().parent.parent
sys.path.insert(0,str(ROOT/'code'))
from study import *
from PIL import Image


def main():
    signature=read(ROOT/'review/render_binding.json')
    assert signature['export_auditor']['sha256']==sha(__file__)
    directory=ROOT/'reports/figures';review=ROOT/'review'
    env=dict(os.environ);env['PATH']=os.pathsep.join(x for x in env['PATH'].split(os.pathsep) if Path(x).is_dir());env['PYTHONIOENCODING']='utf-8'
    fonts=Path(r'C:\Program Files\MiKTeX\miktex\bin\x64\pdffonts.exe');info=fonts.with_name('pdfinfo.exe')
    assert fonts.is_file() and info.is_file()
    dimensions=dict(paired_metrics=(7.2,3.5),iou_tolerance=(7.2,3.7),miss_diagnosis=(7.2,4.5),**{f'case_{i}':(7.2,9.1) for i in range(1,5)})
    records=[];files=[]
    for name,(w,h) in dimensions.items():
        png=directory/(name+'.png');gray=directory/(name+'_grayscale.png')
        with Image.open(png) as im,Image.open(gray) as gm:
            assert im.size==gm.size and abs(im.width-w*300)<2 and abs(im.height-h*300)<2
            assert gm.mode=='L' and all(abs(d-300)<.02 for d in im.info['dpi']) and all(abs(d-300)<.02 for d in gm.info['dpi'])
        pdf=directory/(name+'.pdf');svgpath=directory/(name+'.svg')
        proc=subprocess.run([str(fonts),str(pdf)],capture_output=True,text=True,encoding='utf-8',errors='replace',env=env)
        prefix=review/(name+'_pdffonts')
        prefix.with_suffix('.stdout.txt').write_text(proc.stdout,encoding='utf-8');prefix.with_suffix('.stderr.txt').write_text(proc.stderr,encoding='utf-8')
        assert proc.returncode==0,(name,proc.returncode,proc.stdout,proc.stderr)
        assert 'Type 3' not in proc.stdout and 'Type3' not in proc.stdout
        table=[line for line in proc.stdout.splitlines()[2:] if line.strip()]
        assert table and all(re.search(r'\byes\s+yes\s+yes\b',line) for line in table),proc.stdout
        pinfo=subprocess.run([str(info),str(pdf)],capture_output=True,text=True,encoding='utf-8',errors='replace',env=env)
        assert pinfo.returncode==0 and re.search(r'Pages:\s+1\b',pinfo.stdout)
        match=re.search(r'Page size:\s+([\d.]+) x ([\d.]+) pts',pinfo.stdout);assert match,pinfo.stdout
        pw,ph=map(float,match.groups());assert abs(pw/72-w)<.01 and abs(ph/72-h)<.01
        vector=ET.parse(svgpath).getroot();ns={'s':'http://www.w3.org/2000/svg'}
        assert vector.findall('.//s:text',ns)
        sw=float(vector.attrib['width'].removesuffix('pt'));sh=float(vector.attrib['height'].removesuffix('pt'))
        assert abs(sw/72-w)<.01 and abs(sh/72-h)<.01
        images=vector.findall('.//s:image',ns);assert name.startswith('case_') or not images
        files += [entry(x) for x in (png,gray,pdf,svgpath)]
        records.append(dict(name=name,size_inches=[w,h],actual_pdffonts_exit0=True,all_fonts_embedded=True,no_Type3=True,
            actual_font_table=proc.stdout,stderr_preserved=entry(prefix.with_suffix('.stderr.txt')),svg_source_rasters=len(images)))
    checker=Path(r'C:\Users\DeepLearningGroup\.codex\skills\math-modeling\tools\figure\scripts\check_figure.py')
    env['PATH']=str(fonts.parent)+os.pathsep+env['PATH']
    command=[sys.executable,'-B',str(checker),*[x['path'] for x in files],'--strict','--min-dpi','300']
    strict=subprocess.run(command,capture_output=True,text=True,encoding='utf-8',errors='replace',env=env)
    (review/'strict_figure_audit.stdout.txt').write_text(strict.stdout,encoding='utf-8')
    (review/'strict_figure_audit.stderr.txt').write_text(strict.stderr,encoding='utf-8')
    assert strict.returncode==0,(strict.stdout,strict.stderr)
    value=dict(status='PASS_LOCAL_EXPORTS_AND_ACTUAL_PDFFONTS',created_utc=utc_now(),files=files,records=records,
        actual_pdffonts_calls=7,explicit_strict_files=28,strict_exit_code=0,no_Type3=True,actual_color_gray_views_still_required=14,
        executable=entry(fonts),same_author=True,independent_P2=False,
        warnings='Intentional case photos/heatmaps are raster in SVG/PDF; quantitative plots/text/boxes remain vector. check_figure may lack pypdf; actual MiKTeX font tables are required separately. MiKTeX cache stderr preserved, not hidden.')
    immutable(review/'export_audit.json',value)
    print(json.dumps(dict(status=value['status'],files=28,pdfs_checked=7,actual_visual_QA_separate=True)),flush=True)


if __name__=='__main__':main()
