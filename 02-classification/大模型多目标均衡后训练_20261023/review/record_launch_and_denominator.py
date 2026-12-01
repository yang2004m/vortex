from pathlib import Path
import sys,json,hashlib,datetime
import torch
p=Path(sys.argv[1]);torch.manual_seed(29);toy=torch.nn.Linear(5,3,bias=False,dtype=torch.float64);x=torch.randn(4,5,dtype=torch.float64);y=torch.tensor([0,1,2,1]);w=torch.tensor([1,2,3,1],dtype=torch.float64)/1.2
losses=torch.nn.functional.cross_entropy(toy(x),y,reduction='none');expected=(losses*w).sum()/4;g=torch.autograd.grad(expected,toy.weight)[0];toy.zero_grad()
for i in range(4):(torch.nn.functional.cross_entropy(toy(x[i:i+1]),y[i:i+1])*w[i]/4).backward()
error=float((g-toy.weight.grad).abs().max());wrong=float((losses*w).sum()/w.sum());assert error<1e-12 and abs(float(expected)-wrong)>1e-3
out={'state':'pass','optimizer_updates':0,'model_generation_calls':0,'fixture':'four synthetic samples; global train mean1.2 differs from mini-batch mean1.75','batch_weights_sum':float(w.sum()),'correct_fixed_denominator':4,'gradient_max_error':error,'correct_loss':float(expected),'incorrect_batch_weight_normalized_loss':wrong,'frozen_common_source_sha256':hashlib.sha256((p/'code/common.py').read_bytes()).hexdigest()};f=p/'review/denominator_supplement.json';f.write_text(json.dumps(out,indent=2),encoding='utf-8')
s=json.loads((p/'results/pipeline_status.json').read_text(encoding='utf-8'));t=json.loads((p/'results/train_status.json').read_text(encoding='utf-8'));proc=json.loads((p/'process.json').read_text(encoding='utf-8'))
launch={'session_id':6872,'driver_pid':s['driver_pid'],'child_stub_pid':proc['child_pid'],'actual_training_pid':t['pid'],'binding_sha256':s['binding_sha256'],'root':str(p),'started_utc':t['started_utc'],'training_stdout':str(p/'logs/training_stdout.log'),'training_stderr':str(p/'logs/training_stderr.log'),'formal_update_limit':180,'new_generate_limit':39,'preflight_actual_artificial_updates':3,'duplicate_launch_forbidden':True}
(p/'launch.json').write_text(json.dumps(launch,ensure_ascii=False,indent=2),encoding='utf-8');(p/'review/work_status.json').write_text(json.dumps({'state':'formal_training_running','session_id':6872,'driver_pid':s['driver_pid'],'training_pid':t['pid'],'binding_sha256':s['binding_sha256']},indent=2),encoding='utf-8')
print(json.dumps({'launch':launch,'denominator_test':out},ensure_ascii=True))
