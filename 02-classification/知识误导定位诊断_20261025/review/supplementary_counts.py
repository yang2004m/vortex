from pathlib import Path
import json,csv,hashlib,sys
R=Path('D:/classification/知识误导定位诊断_20261025')
p=json.loads((R/'protocol.json').read_text(encoding='utf-8'));sys.path.insert(0,p['dependency_path']);sys.path.insert(0,str(R/'code'));sys.path.insert(0,str(R/'review'))
import analyze
def read(n):return json.loads((R/n).read_text(encoding='utf-8-sig'))
def write(n,d):
 with (R/n).open('x',encoding='utf-8') as f:json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False)
def main():
 assert read('review/numeric_audit.json')['state']=='PASS'
 rows=list(csv.DictReader((R/'results/per_image_metrics.csv').open(encoding='utf-8-sig',newline='')))
 base={r['id']:r for r in rows if r['condition']=='P0_basic' and float(r['threshold'])==.5}
 more=[]
 for a in p['arms']:
  rr=[r for r in rows if r['condition']==a and float(r['threshold'])==.5]
  multi=[r for r in rr if int(r['gt_count'])>=2]
  tp=sum(int(r['tp']) for r in multi);fp=sum(int(r['fp']) for r in multi);fn=sum(int(r['fn']) for r in multi)
  positive=[r for r in rr if int(r['gt_count'])>0]
  more.append({'condition':a,'multiple_images':len(multi),'multiple_all_box_tp':tp,'multiple_all_box_fp':fp,'multiple_all_box_fn':fn,'multiple_all_box_f1':2*tp/(2*tp+fp+fn),'multiple_mean_prediction_count':sum(int(r['prediction_count']) for r in multi)/len(multi),'multiple_mean_matched_targets':tp/len(multi),'positive_images_any_hit_gained_vs_basic':sum(int(base[r['id']]['tp'])==0 and int(r['tp'])>0 for r in positive),'positive_images_any_hit_lost_vs_basic':sum(int(base[r['id']]['tp'])>0 and int(r['tp'])==0 for r in positive)})
 write('review/supplementary_count_diagnostics.json',{'role':'descriptive supplementary counts only; no new inference, training, or primary scoring changes','rows':more,'note':'Multiple-any-hit can hide losing the second target; ordinary multi-target counts are kept separate'})
 with (R/'results/multiple_target_count_diagnostics.csv').open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(more[0]));w.writeheader();w.writerows(more)
 print(json.dumps({'state':'PASS','supplementary_counts':more},ensure_ascii=True))
if __name__=='__main__':main()

