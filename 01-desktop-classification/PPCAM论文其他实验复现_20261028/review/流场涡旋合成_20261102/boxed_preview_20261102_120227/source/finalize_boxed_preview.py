"""One-time technical artifact receipt after actual visual inspection; no semantic approval."""
from pathlib import Path
import json,hashlib,shutil,zipfile
from datetime import datetime,timezone
from PIL import Image
import numpy as np
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    latest=json.loads((ROOT/'latest_boxed_preview.json').read_text(encoding='utf-8'))
    out=Path(latest['output']);m=json.loads((out/'manifest.json').read_text(encoding='utf-8'))
    checked=[]
    for r in m['records']:
        ip=out/r['image'];mp=out/r['mask']
        assert sha(ip)==r['sha256'] and sha(mp)==r['mask_sha256']
        for p in [ip,mp]:
            with Image.open(p) as im:assert im.mode=='L' and im.size==(440,440)
        q=np.array(json.loads((out/'centerlines'/f"centerline_{r['id']}.json").read_text(encoding='utf-8'))['xy'])
        assert q.shape==(1150,2) and np.isfinite(q).all()
        b=np.array(r['draft_design_region_xyxy']);assert (b>=0).all() and (b<=440).all() and (b[2:]>b[:2]).all()
        checked.append(r['id'])
    analysis=Path(m['analysis_directory']);report=out/'人工框形态分析.md'
    shutil.copy2(analysis/'人工框形态分析.md',report)
    shutil.copy2(analysis/'statistics.json',out/'human_box_statistics.json')
    receipt={'created_utc':datetime.now(timezone.utc).isoformat(),'technical_file_checks':'PASS','checked_images':checked,
        'actual_visual_inspection':{'boxed_context_crops':32,'real_full_resolution_sources':5,'final_native_size_synthetic_images':5,'final_comparison_montage':True},
        'observations':['The local folds follow five human-accepted ridge configurations at approximately reference scale.',
            'Open narrow dark slits and asymmetric incoming/returning limbs replace the previous large spiral disc.',
            'Fine texture, diffuse curtain complexity and brightness transitions remain smoother than the real images; not approved as training-ready.',
            'Image 02 has a very tight, pointed central turn; image 03 has an especially clean inner slit. These remain design limitations.'],
        'no_real_pixels_in_generated_images':True,'reference_derivative_not_independent_observation':True,
        'local_regions_are_design_drafts_not_verified_labels':True,'user_semantic_acceptance':'pending',
        'new_training':0,'new_model_forwards':0,'new_optimizer_updates':0,
        'history_preserved':{'first_geometry_draft':'boxed_preview_20261102_115154',
            'failed_render_attempt':'boxed_preview_20261102_115347: ValueError from vector shape; zero images written; source snapshot retained',
            'rejected_spike_render':'boxed_preview_20261102_115417: normal-stamp caustics rejected after actual viewing'},
        'source_sha256':{p.name:sha(p) for p in sorted((out/'source').iterdir()) if p.is_file()}}
    rp=out/'quality_receipt.json';assert not rp.exists()
    rp.write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    shutil.copy2(__file__,out/'source'/Path(__file__).name)
    archive=Path(latest['archive'])
    with zipfile.ZipFile(archive,'a',zipfile.ZIP_DEFLATED) as z:
        for p in [report,out/'human_box_statistics.json',rp,out/'source'/Path(__file__).name]:z.write(p,Path(out.name)/p.relative_to(out))
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
    latest['archive_sha256']=sha(archive);latest['quality_receipt']=str(rp)
    (ROOT/'latest_boxed_preview.json').write_text(json.dumps(latest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'checked_images':len(checked),'archive':str(archive),'sha256':latest['archive_sha256']},ensure_ascii=False))
if __name__=='__main__':main()
