"""CPU artifact checks; records visual notes only after the images were actually viewed."""
import json,hashlib,zipfile
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    latest=json.loads((ROOT/'latest_preview.json').read_text(encoding='utf-8'))
    out=Path(latest['output']);manifest=json.loads((out/'manifest.json').read_text(encoding='utf-8'))
    assert manifest['version']=='material_emission_sheet_v2' and len(manifest['records'])==5
    for r in manifest['records']:
        for field,hashfield in [('image','sha256'),('mask','mask_sha256')]:
            p=out/r[field];assert sha(p)==r[hashfield]
            with Image.open(p) as im:assert im.size==(440,440) and im.mode=='L'
        q=np.array(json.loads((out/'centerlines'/f"centerline_{r['id']}.json").read_text())['xy'])
        assert np.isfinite(q).all() and ((q>=0)&(q<440)).all()
    ref=ROOT.parent.parent/'Qwen轻量形态定位_一键实验_20261102/real_previews/20261102_105028/inputs'
    refs=[ref/'Ibdf87de00b1a5eb4f388.jpg',ref/'I982f73d7ed0332f4ceae.jpg']
    receipt={'output':str(out),'all_five_native_size_mode_sha_centerline_checks':'PASS',
        'visual_inspection':'five samples viewed at native resolution and montage; two real originals viewed this turn',
        'observations':['A: dim broad oblique band with a local fold and diffuse wing.',
          'B: brighter extended return fold with an asymmetric luminous limb.',
          'C: two unequal return folds with a broad brighter connection and diffuse lower wing.',
          'D: broad bright oblique fold, but its elongated oval center still looks too regular, resembling a spiral disc.',
          'E: a wide hooked limb within a mostly vertical band and faint neighboring emission.',
          'Spatial texture and width variation exceed the prior preview, but some folds remain idealized.'],
        'reference_files':[{'path':str(p),'sha256':sha(p),'use':'visual design reference only, no pixels copied'} for p in refs],
        'source_sha256':{p.name:sha(p) for p in sorted((out/'source').iterdir()) if p.is_file()},
        'human_morphology_acceptance':'pending','physical_validation':False,'new_model_forwards':0,'new_optimization':0,'training_paused':True}
    target=out/'quality_receipt.json';assert not target.exists()
    target.write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    # Supplement the existing archive with this newly generated receipt; history is retained.
    with zipfile.ZipFile(latest['archive'],'a',zipfile.ZIP_DEFLATED) as z:z.write(target,Path(out.name)/target.name)
    with zipfile.ZipFile(latest['archive']) as z:assert z.testzip() is None
    latest['sha256']=sha(Path(latest['archive']));latest['quality_receipt']=str(target)
    (ROOT/'latest_preview.json').write_text(json.dumps(latest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'images_checked':5,'receipt':str(target),'archive_sha256':latest['sha256']},ensure_ascii=False))
if __name__=='__main__':main()
