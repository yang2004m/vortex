"""Second visual-QA pass of this gallery's own drafts, never source experiments."""
import argparse,time
from pathlib import Path
import matplotlib.pyplot as plt
from build_gallery import read,write,figure_for,setup_style,utc,sha

def main(out,preview_only=False):
    out=Path(out);data=read(out/'data.json');methods=read(out/'methods.json')
    setup_style(journal='general',lang='zh',use_sciplots=False)
    plt.rcParams.update({'svg.fonttype':'none','pdf.fonttype':42,'axes.unicode_minus':False})
    qa=[];start=time.time()
    for i,row in enumerate(data[:1] if preview_only else data):
        issues=figure_for(row,methods,out,i);qa.append({'id':row['id'],'layout_issues':issues})
        if (i+1)%10==0:print(f'LAYOUT FIX {i+1}/100 ({time.time()-start:.1f}s)',flush=True)
    write(out/('layout_QA_preview_v2.json' if preview_only else 'layout_QA_v2.json'),{'utc':utc(),'changes':'Explicitly disable constrained-layout placeholder; reserve header/footer and colorbar space','results':qa})
    print('LAYOUT PASS COMPLETE',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--preview-only',action='store_true');a=p.parse_args();main(a.out,a.preview_only)
