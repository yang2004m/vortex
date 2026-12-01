"""Bind the final manually inspected views; never auto-approve a new render."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib
import json
import re
import subprocess
from PIL import Image

ROOT=Path(__file__).absolute().parent.parent
# These exact files were actually opened in color/grayscale by root in turn.
MANUALLY_VIEWED={
    'bottlenecks.png':'4f7082a04c309c4e5fa1bf52c90fe860893acd0f1248ac084f89e2109f03201b',
    'bottlenecks_grayscale.png':'6cc551df4f17f590313a16f93366d567cd616242dbac5052e8a1b2b53b04f7bf',
    'diagnostic_cases.png':'4ddb8f32e8e56fe34c0e534badc1640af34b77282158e14d864a43f04c7f2a42',
    'diagnostic_cases_grayscale.png':'8eb570ecb32e363937710c6a2d6e1b2849075c15156c6e8afa25f5ae997f2e97',
}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def read(rel):return json.loads((ROOT/rel).read_text('utf-8'))
def save(rel,value):
    (ROOT/rel).write_bytes((json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf-8'))


def main():
    now=datetime.now(timezone.utc).isoformat()
    a=read('results/analysis.json')
    for m in a['posthoc_best_individual_thresholds']:assert m['f1']<.7
    images=[]
    for name,expected_sha in MANUALLY_VIEWED.items():
        p=ROOT/'reports/figures'/name
        assert sha(p)==expected_sha,'New render requires actual reinspection: '+name
        im=Image.open(p)
        expected_size=(2160,1770) if 'bottlenecks' in name else (2160,1140)
        assert im.size==expected_size and min(im.info['dpi'])>=299.9
        images.append(dict(path=str(p),sha256=expected_sha,pixels=list(im.size),dpi=list(im.info['dpi']),actual_opened=True))
    fonts=read('review/pdf_font_audit.json')
    pdfinfo=Path('C:/Program Files/MiKTeX/miktex/bin/x64/pdfinfo.exe')
    dimensions=[]
    for item in fonts['files']:
        assert re.search(r'CID TrueType\s+Identity-H\s+yes\s+yes\s+yes',item['stdout'])
        assert sha(item['path'])==item['sha256']
        proc=subprocess.run([str(pdfinfo),item['path']],capture_output=True,text=True,encoding='utf-8',errors='replace')
        assert proc.returncode==0
        m=re.search(r'Page size:\s+([\d.]+)\s+x\s+([\d.]+)\s+pts',proc.stdout)
        dims=tuple(float(m.group(i))/72 for i in (1,2))
        target=(7.2,5.9) if 'bottlenecks' in item['path'] else (7.2,3.8)
        assert all(abs(x-y)<.0001 for x,y in zip(dims,target))
        dimensions.append(dict(path=item['path'],size_inches=dims,pdfinfo_stdout=proc.stdout))
    selection=read('review/diagnostic_case_selection.json')
    replay=ROOT.parent/'几何回放迁移对照_20261019'
    rows=json.loads((replay/'results/oof_records.json').read_text('utf-8'))['records']
    for c in selection['cases']:
        original=next(x for x in rows if x['id']==c['id'] and x['seed']==2026 and x['arm']=='geometry_replay')
        assert c['original_sha256']==original['image_sha256']==sha(c['original_path'])
    save('review/final_visual_review.json',dict(status='PASS_ACTUAL_FINAL_VISUAL_REVIEW',created_utc=now,
        reviewer='root, same author; not independent review',render_round=3,opened_final_views=images,
        observations={
            'bottlenecks_color':'Four panels: fold0 markers0.27-0.38; all strict-IoU threshold curves below0.70; real/synthetic ECDFs clearly separated. Zero-IoU cross fully visible. Scatter legend outside data. No overlapping labels, cropped numbers, hidden data or unsupported significance symbols.',
            'bottlenecks_grayscale':'Circle/square/triangle identify seeds; solid/dashed/dotted score-sensitivity lines and solid/dashed ECDFs readable. GT stability uses x/triangle/circle. Captions and all axes readable.',
            'diagnostic_cases_color':'Solid cyan provided GT and dashed orange raw proposal agree with frozen native coordinates. Casea proposal larger and somewhat below GT; caseb fits GT but score0.028; casec mostly below-right of GT. Scores, IoUs, dates and IDs match source. Labels, legend and disclaimer separated.',
            'diagnostic_cases_grayscale':'Solid/dashed rectangles separate GT from raw proposal. Underlying original image content preserved. No text overlap, box edge cut or illegible marks. Crops are outcome/GT-guided illustrations, not inference crops or representative efficacy samples.'},
        dimensions=dimensions,exact_sizes_consistent=True,actual_pdf_embedded_cid_truetype=True,no_type3=True,
        programmatic_layout=read('review/programmatic_layout.json'),original_image_sha_verified=3))
    local=read('review/local_analysis_acceptance.json')
    assert local['status']=='PASS_LOCAL_CACHED_ANALYSIS' and local['input_signatures_reverified']==1939
    save('review/user_goal_clarification.json',dict(recorded_utc=now,
        request='我感觉，适量的画大和花小是没问题的，只要不错画就行，这个是跟阈值有关系吗？',
        interpretation='Separate approximate location correctness from box extent fit; recompute illustrative supplementary metrics with unchanged predictions.',
        changes_to_original_primary_metric=False,formal_new_metric_adopted=False,
        evidence='results/localization_tolerance.json',new_training=False))
    save('results/project_status.json',dict(state='cached_bottleneck_and_tolerance_analysis_locally_verified',updated_utc=now,
        optimizer_updates=0,new_inference=0,primary_f1_mean_unchanged=a['mean_official']['f1'],
        supplementary_tolerance_f1=read('results/localization_tolerance.json')['mean_f1'],
        target_70_achieved=False,next_round_started=False,independent_reviewer=False,
        report='reports/为什么F1低及冲击70的方案.md'))
    destination=ROOT/'results/reproduction_manifest.json'
    files=[]
    for p in sorted(ROOT.rglob('*')):
        if p.is_file() and p!=destination:
            files.append(dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size))
    inp=read('review/input_manifest.json')
    save('results/reproduction_manifest.json',dict(created_utc=now,root=str(ROOT),files=files,entry_count=len(files),
        external_input_manifest=dict(path=str(ROOT/'review/input_manifest.json'),sha256=sha(ROOT/'review/input_manifest.json'),entries=len(inp['files'])),
        commands=['python -B code/analyze_bottlenecks.py','python -B code/check_tolerance.py',
                  'python -B code/render_diagnostics.py','python -B code/compose_report.py','python -B code/finalize_analysis.py'],
        runtime='D:/CodexEnvs/classification/python.exe',optimizer_updates=0,new_inference=0,
        manual_review='Finalizer accepts only the four actually observed PNG hashes. Any different render requires actual reopening and a new observation record; never just update hash constants.',
        manifest_excludes_itself=True,overall_project_target_70_not_yet_achieved=True))
    print('PASS: 4 final actual visual views; exact canvases/300dpi; actual embedded TrueType PDF fonts; 3 original-image SHAs; manifest',len(files),'files')
    print('Report SHA',sha(ROOT/'reports/为什么F1低及冲击70的方案.md'))


if __name__=='__main__':main()
