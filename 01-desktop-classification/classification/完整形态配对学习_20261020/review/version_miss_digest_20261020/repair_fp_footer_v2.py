"""Version only the FP display footer: unmatched prediction, not unmatched GT."""
import hashlib,importlib.util,inspect,json,textwrap
from datetime import datetime,timezone
from pathlib import Path
OUT=Path(__file__).resolve().parent
def ent(p):
 p=Path(p);b=p.read_bytes();return dict(path=str(p),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
spec=importlib.util.spec_from_file_location('fp_display_v1',OUT/'build_fp_review.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
prior=json.loads((OUT/'fp_presentation_binding.json').read_text(encoding='utf-8'))
assert ent(OUT/'build_fp_review.py')==prior['script']
with (OUT/'fp_footer_v2_binding.json').open('x',encoding='utf-8') as f:
 json.dump(dict(created_utc=datetime.now(timezone.utc).isoformat(),script=ent(__file__),original_script=prior['script'],source_data=ent(OUT/'comparison_data.json'),FP_data=ent(OUT/'fp_data.json'),change='Replace footer Unmatched GT with Unmatched prediction; preserve photo pixels/GT/prediction coordinates and all counts. Re-render to new names and recheck fonts.'),f,ensure_ascii=False,indent=2)
m.d=json.loads((OUT/'comparison_data.json').read_text(encoding='utf-8'));m.ims=m.d['images']
m.fp=json.loads((OUT/'fp_data.json').read_text(encoding='utf-8'));m.preds=m.fp['predictions'];m.images=m.fp['images']
source=inspect.getsource(m.main)
start=source.index('\n setup_style(')+1
end=source.index('\n print(',start)
render=textwrap.dedent(source[start:end])
assert render.count('Unmatched GT is a scoring definition')==1
render=render.replace('Unmatched GT is a scoring definition','Unmatched prediction is a scoring definition')
render=render.replace('fp_all_images_page','fp_all_images_v2_page').replace('fp_layout_audit.json','fp_layout_audit_v2.json').replace('fp_strict_export.','fp_strict_export_v2.').replace('fp_export_audit.json','fp_export_audit_v2.json')
exec(compile(render,str(__file__)+'::versioned_render','exec'),m.__dict__)
print(json.dumps({'repaired_footer':True,'pages':3,'new_names':'fp_all_images_v2_page1/2/3','model_forwards':0}))
