from pathlib import Path
import json,win32com.client
R=Path(__file__).resolve().parent;S=R.parents[2]/'PPT画图';O=R/'reference_style_review'
app=win32com.client.DispatchEx('PowerPoint.Application');app.DisplayAlerts=1
outputs=[]
try:
    for name,numbers in [('001',[1,2]),('003',[1,2]),('007',[1,2]),('011',[1,2]),('012',[1,2]),('015',[1,2])]:
        p=app.Presentations.Open(str(S/(name+'.pptx')),ReadOnly=-1,Untitled=0,WithWindow=0)
        try:
            for n in numbers:
                out=O/f'{name}_slide{n}.png'
                p.Slides(n).Export(str(out),'PNG',2000,round(2000*p.PageSetup.SlideHeight/p.PageSetup.SlideWidth))
                outputs.append(str(out));print(f'{name} slide {n}',flush=True)
        finally:p.Close()
finally:app.Quit()
(O/'render_receipt.json').write_text(json.dumps(dict(status='PASS',reference_files_modified=False,outputs=outputs),indent=2),encoding='utf-8')
