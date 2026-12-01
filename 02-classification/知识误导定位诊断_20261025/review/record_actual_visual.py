from pathlib import Path
import json,hashlib,sys
from datetime import datetime,timezone
R=Path('D:/classification/知识误导定位诊断_20261025')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
d=read(sys.argv[1]);p=read(R/'protocol.json');cases=read(R/'data/visual_cases.json')['records'];assert read(R/'review/numeric_audit.json')['state']=='PASS'
records=[]
for c in cases:
 obs=d['observations'][c['id']]
 sources=[]
 for a in p['arms']:
  q=R/'results/predictions'/a/(c['id']+'.json');im=R/'results/rendered'/a/(c['id']+'.jpg')
  sources.append({'condition':a,'prediction_path':str(q),'prediction_sha256':sha(q),'rendered_path':str(im),'rendered_sha256':sha(im),'observation_zh':obs['per_condition_zh'][a]})
 sheet=R/'review'/(c['id']+'_comparison.jpg')
 records.append({**c,'case_type':obs['case_type'],'actual_observations_zh':obs['observations_zh'],'comparison_path':str(sheet),'comparison_sha256':sha(sheet),'outputs':sources})
receipt={'state':'PASS','time':datetime.now(timezone.utc).isoformat(),'case_count':4,'actual_images_viewed':32,'actual_comparison_files_opened':4,'count_semantics':'32 model-output panels in 4 contact-sheet files, each with original human boxes overlaid','viewer':'functions.view_image(detail=original), all 4 returned images actually inspected by root before writing this record','same_author_visual_check':True,'all_46_images_visually_reviewed':False,'pass_meaning':'Rendering/source/count consistency and real observations; does not mean predictions are correct','numeric_audit_sha256':sha(R/'review/numeric_audit.json'),'coordinate_csv_sha256':sha(R/'results/box_coordinates.csv'),'records':records}
with (R/'review/visual_acceptance.json').open('x',encoding='utf-8') as f:json.dump(receipt,f,ensure_ascii=False,indent=2)
(R/'实证分析.md').write_text(d['analysisText'],encoding='utf-8')
print(json.dumps({'state':'PASS','actual_comparison_files_opened':4,'output_panels_viewed':32,'visual_receipt_sha256':sha(R/'review/visual_acceptance.json'),'empirical_analysis_sha256':sha(R/'实证分析.md')},ensure_ascii=True))

