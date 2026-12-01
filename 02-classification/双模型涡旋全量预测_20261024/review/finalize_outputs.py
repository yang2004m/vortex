import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'code'))
from job_io import *
from metrics import parse
import argparse,traceback

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--wait',action='store_true');args=ap.parse_args();start=time.perf_counter()
 while True:
  st=read(ROOT/'results/pipeline_status.json') if (ROOT/'results/pipeline_status.json').exists() else {}
  if st.get('state')=='all_predictions_complete_pending_local_audit':break
  if st.get('state')=='complete_local_audit':return
  if st.get('state')=='failed':raise RuntimeError('Inference failed; inspect preserved errors before any recovery')
  assert args.wait and time.perf_counter()-start<13*3600,'Outputs not complete yet'
  time.sleep(30)
 binding=verify_binding();rr=cases();assert len(rr)==P['cases']==3138 and len({c['id'] for c in rr})==len({c['sha256'] for c in rr})==3138;assert sum(len(c['aliases']) for c in rr)==15573
 assert read(ROOT/'review/detector_regression.json')['state']=='PASS' and read(ROOT/'review/detector_regression.json')['actual_images']==39
 assert read(ROOT/'review/qwen_regression.json')['state']=='PASS' and read(ROOT/'review/qwen_regression.json')['actual_new_generation']
 expected_boxes={};allrows={m:[] for m in ['qwen','detector']};parsed_invalid={m:0 for m in allrows};caps=0
 for c in rr:
  assert sha(c['path'])==c['sha256']
  for m in allrows:
   r=read(pred_path(m,c));validate_row(r,c,m,binding);assert r['optimizer_updates']==0 and r['width']==c['width'] and r['height']==c['height'];verify_entry(r['render']);assert r['input_sha256'];allrows[m].append(r)
   from PIL import Image
   with Image.open(r['render']['path']) as im:assert im.size==(c['width'],c['height']+45);im.verify()
   if m=='qwen':
    p=parse(r['raw_output'],c['width'],c['height'],repair=False);assert p==r['parse'];assert [[b[k] for k in ['x1','y1','x2','y2']] for b in r['boxes']]==p['boxes'];assert all(b['score'] is None for b in r['boxes']);parsed_invalid[m]+=not (p['json_ok'] and p['schema_ok']);caps+=r['wall_stop_hit'] or r['token_cap_hit']
   else:assert all(b['score']>=.3 for b in r['boxes'])
   for i,b in enumerate(r['boxes'],1):expected_boxes[(m,c['id'],'P'+str(i))]=b
 with (ROOT/'results/box_coordinates.csv').open(encoding='utf-8-sig',newline='') as f:csvrows=list(csv.DictReader(f))
 assert len(csvrows)==len(expected_boxes) and len({(x['model'],x['id'],x['prediction_id']) for x in csvrows})==len(expected_boxes)
 for row in csvrows:
  b=expected_boxes[(row['model'],row['id'],row['prediction_id'])]
  assert all(float(row[k])==b[k] for k in ['x1','y1','x2','y2']);assert (row['score']=='' and b['score'] is None) or float(row['score'])==b['score']
 with (ROOT/'results/image_results.csv').open(encoding='utf-8-sig',newline='') as f:imagerows=list(csv.DictReader(f))
 assert len(imagerows)==6276 and len({(x['model'],x['id']) for x in imagerows})==6276
 for m in allrows:
  combined=read(ROOT/'results'/('predictions_'+m+'.json'));assert {r['id']:digest(r) for r in combined['records']}=={r['id']:digest(r) for r in allrows[m]};assert read(ROOT/'results'/('status_'+m+'.json'))['state']=='complete'
 attempts=[read(p) for p in (ROOT/'results/attempts').glob('*.json')];assert all(a['state']=='committed' for a in attempts);actual_calls=len(attempts);cached=sum(r['provenance']=='verified_previous_inference' for r in allrows['qwen']);assert actual_calls+cached==3138
 for fold in range(3):
  t=read(ROOT/('review/qwen_terminal_fold'+str(fold)+'.json'));src=next(s for s in P['qwen']['source_finals'] if s['fold']==fold);assert t['adapter_sha256']==src['adapter_state_sha256'] and t['canonical_base_sha256']==t['raw_base_sha256']=='55656bbb52422c6c62e38a46de278b122a03c60aac39efde97ccfdd515867cea' and not t['any_grad_present']
 counts={m:dict(images=len(v),boxes=sum(len(r['boxes']) for r in v),with_boxes=sum(bool(r['boxes']) for r in v),without_boxes=sum(not r['boxes'] for r in v),invalid_output=parsed_invalid[m]) for m,v in allrows.items()};audit=dict(state='PASS',time=utc(),binding_sha256=binding,scope='same-author local numeric/file audit, not independent scientific validation',counts=counts,unique_images=3138,source_aliases=15573,exported_coordinate_rows=len(csvrows),exported_image_rows=len(imagerows),verified_render_files=6276,original_image_SHA_verified=3138,qwen_actual_generations=actual_calls,qwen_signed_cache_reuses=cached,qwen_stop_or_token_caps=caps,training_updates=0,global_F1=None,reason_F1_unavailable='No complete spatial ground truth for this batch; image-level vortex labels are not boxes',all_model_and_input_signature_checks=True,all_CSV_coordinates_exactly_match_JSON=True)
 dump(ROOT/'review/output_numeric_audit.json',audit)
 report=['# 全量双模型预测交付说明','',f'全部3,138张不同的真实极光图片已由两模型处理，保留15,573个原始来源路径。新增训练0步。','',f'- Qwen：有框{counts["qwen"]["with_boxes"]}张，无框{counts["qwen"]["without_boxes"]}张，总框{counts["qwen"]["boxes"]}。',f'- 专用448：有框{counts["detector"]["with_boxes"]}张，无框{counts["detector"]["without_boxes"]}张，总框{counts["detector"]["boxes"]}。',f'- Qwen实际新生成{actual_calls}次；按图片、输入张量、相同历史权重和生成规则验签复用{cached}次。',f'- Qwen格式异常{parsed_invalid["qwen"]}张；达到时间/输出长度上限{caps}张，原始回答均保留。','','框坐标见 `results/box_coordinates.csv`，原图像素xyxy（左上角为原点，x向右、y向下），不取整。完整JSON包括模型SHA、输入SHA、原始回答、解析状态与专用模型分数。无框图片在 `results/image_results.csv` 中保留；所有来源在 `data/source_aliases.csv`。','','专用模型采用原seed26的3个日期fold权重；历史已知日期用原留出fold，其余固定fold0。Qwen同样分配fold；并未为整批训练一个新模型、进行模型集成或改阈值。旧的74.42%是历史39图内部OOF结果，本批无完整空间真值，不能计算新的全量F1。','','不同副本90张标签冲突、5张现有人工作业无框及6张不确定意见全部保留并标识。预测不是人工真值，不修改原图与旧结果。','','本地文件/数值验收：6,276份逐图预测、6,276张标框图、全部坐标CSV与JSON逐项一致；原图SHA全部核对；两模型原始运行与状态签名通过。实际读图抽查另见 `review/visual_spotcheck.json`，不宣称逐张人工检查了整批图片。']
 p=writable(ROOT/'交付说明.md');p.write_text('\n'.join(report),encoding='utf-8')
 visual=read(ROOT/'review/visual_spotcheck.json') if (ROOT/'review/visual_spotcheck.json').exists() else {'state':'pending'};state='complete_local_audit' if visual.get('state')=='PASS' else 'numeric_complete_pending_visual_spotcheck';dump(ROOT/'results/pipeline_status.json',dict(state=state,time=utc(),counts=counts,training_updates=0,binding_sha256=binding,audit=str(ROOT/'review/output_numeric_audit.json')))
 paths=[p for d in ['predictions','renders','results','web','review'] for p in (ROOT/d).rglob('*') if p.is_file() and '.writing.' not in p.name and p.name not in ['reproduction_manifest.json','milestones.json']];paths+=[ROOT/'binding.json',ROOT/'protocol.json',ROOT/'交付说明.md'];dump(ROOT/'reproduction_manifest.json',dict(time=utc(),binding_sha256=binding,original_bound_inputs=read(ROOT/'binding.json')['files'],output_files=[entry(p) for p in paths],scope='all current committed outputs; logs may receive final process-close lines after this timestamp'));print(json.dumps(audit),flush=True)
if __name__=='__main__':
 try:main()
 except BaseException as e:dump(ROOT/('review/output_audit_failure_'+str(os.getpid())+'.json'),dict(time=utc(),error=repr(e),traceback=traceback.format_exc()));raise
