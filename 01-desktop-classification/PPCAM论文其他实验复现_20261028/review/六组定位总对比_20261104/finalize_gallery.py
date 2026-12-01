import argparse,csv,json,shutil
from pathlib import Path
from build_gallery import ROOT,read,write,sha,utc
from check_figure import check_figure

def main(out):
    out=Path(out).resolve();data=read(out/'data.json');methods=read(out/'methods.json')
    assert len(data)==100 and len(methods)==6
    checked=[]
    for p in sorted((out/'figures').iterdir()):
        if p.suffix.lower() not in {'.png','.svg','.pdf'}:continue
        issues,info=check_figure(str(p),min_dpi=300)
        assert not any(s=='FAIL' for s,_ in issues),(str(p),issues)
        checked.append({'path':str(p.relative_to(out)),'issues':issues,'info':info})
    assert len(list((out/'figures').glob('*.png')))==100
    for p,h in read(out/'source_bindings.json').items():assert sha(p)==h,'Changed source '+p
    bymethod={m['id']:m for m in methods};count=0
    for r in data:
        assert sha(out/r['original'])==r['image_sha256']
        assert set(r['methods'])==set(bymethod)
        for mid,rec in r['methods'].items():
            source=Path(bymethod[mid]['arm_path'])/'panels'/r['id']
            assert sha(out/(rec['base']+'_box.jpg'))==sha(str(source)+'_box.jpg')
            assert sha(out/(rec['base']+'_heat_original.jpg'))==sha(str(source)+'_heat.jpg')
            assert len(rec['predictions'])<=1;count+=1
    with (out/'comparison.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    assert len(rows)==count==600
    lookup={r['id']:r for r in data}
    for r in rows:
        p=lookup[r['id']]['methods'][r['method']]['predictions']
        assert json.loads(r['xyxy'])==(p[0]['xyxy'] if p else None)
    write(out/'file_audit.json',{'status':'PASS','utc':utc(),'figure_files':checked,'PNG_300dpi_count':100,
        'source_bindings_reverified':True,'original_box_and_original_heat_panels_byte_identical':True,
        'coordinate_CSV_exact_match':True,'method_case_pairs':count})
    write(out/'technical_visual_review.json',{'status':'PASS','utc':utc(),
        'actually_viewed':['preview.png (T0001)','figures/T0050.png','figures/T0100.png','preview_grayscale.png'],
        'checks':['Chinese titles readable with no missing glyphs','Header, labels and colorbar no longer overlap',
            'All panels retain complete original image extent and orientation','Box and heatmap rows aligned in the same method order',
            'CAM-relative and objectness-probability scales explicitly distinguished','Source boxes retained including large full-field boxes and empty outputs',
            'Node DOM test covers all100 cases, presets, palette, auxiliary maps, search and image-file links'],
        'layout_history':'Initial layout-engine interaction caused overlap; explicit global manual-layout mode fixed it. Earlier draft previews retained in review_history.',
        'scope':'Same-author technical display review on listed cases only; not all100 semantic localization review, no TP/FP/FN/F1/IoU computation',
        'new_GPU_forwards':0,'new_optimization_updates':0})
    history=out/'review_history';history.mkdir(exist_ok=True)
    for name in ['preview_before_layout_fix.png','preview_before_global_layout_fix.png','build_gallery_executed_v1.py','layout_QA.json','layout_QA_preview_v2.json']:
        p=out/name
        if p.exists():shutil.move(str(p),str(history/name))
    outputs={str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file() and p.name!='completion_receipt.json'}
    write(out/'completion_receipt.json',{'status':'PASS','utc':utc(),'cases':100,'methods':[m['id'] for m in methods],
        'method_case_pairs':600,'PNG_300dpi_count':100,'new_GPU_forwards':0,'new_optimization_updates':0,
        'F1_IoU_computed':False,'semantic_localization_certified':False,'source_experiments_modified':False,
        'current_builder_sha256':sha(ROOT/'build_gallery.py'),'layout_repair_sha256':sha(ROOT/'repair_layout.py'),
        'outputs_sha256':outputs})
    write(ROOT/'latest_completed.json',{'path':str(out),'gallery':str(out/'index.html'),'utc':utc()})
    print('FINAL GALLERY PASS '+str(out/'index.html'),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();main(a.out)
