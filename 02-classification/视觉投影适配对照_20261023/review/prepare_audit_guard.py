from pathlib import Path
import ast
root=Path(__file__).resolve().parent.parent
p=root/'review/audit_results.py';s=p.read_text(encoding='utf-8')
s=s.replace("p=read(ROOT/'protocol.json');binding=read(ROOT/'binding.json')", "p=read(ROOT/'protocol.json');binding=read(ROOT/'binding.json');pre=read(ROOT/'review/preflight.json');init=read(ROOT/'results/initialization.json');assert pre['state']=='preflight_pass' and len(pre['visual_merger_B_gradients'])==2 and all(v>0 for v in pre['visual_merger_B_gradients'].values());assert init['initial_adapter_sha256']==pre['initial_adapter_sha256'] and init['model_info']['language_initial_sha256']==p['reference_initial_adapter_sha256']")
s=s.replace("lock=read(ROOT/'results/finals.lock.json');assert lock['optimizer_updates']==180 and lock['generation_calls_before_lock']==0", "lock=read(ROOT/'results/finals.lock.json');assert lock['optimizer_updates']==180 and lock['generation_calls_before_lock']==0 and lock['initial_adapter_sha256']==pre['initial_adapter_sha256']")
s=s.replace("c['initial_adapter_sha256']==p['reference_initial_adapter_sha256']", "c['initial_adapter_sha256']==pre['initial_adapter_sha256']")
needle="assert len(c['adapter'])==148 and statesha(c['adapter'])==final['adapter_state_sha256'] and all(torch.isfinite(v).all() for v in c['adapter'].values());del c"
replacement="assert len(c['adapter'])==148 and statesha(c['adapter'])==final['adapter_state_sha256'] and all(torch.isfinite(v).all() for v in c['adapter'].values());visual={n:v for n,v in c['adapter'].items() if '.visual.merger.' in n};assert len(visual)==4 and sum('.language_model.' in n for n in c['adapter'])==144;assert all(torch.count_nonzero(v)>0 for n,v in visual.items() if '.lora_B.' in n);del c"
assert needle in s;s=s.replace(needle,replacement)
s=s.replace("'uniform':u,'weighted':w", "'uniform':u,'visual':w")
s=s.replace('delta_f1_weighted_minus_uniform','delta_f1_visual_minus_uniform').replace('weighted_losses_recomputed','uniform_image_losses_recomputed')
s=s.replace('微批加权梯度、磁盘恢复后下一步','微批梯度、磁盘恢复后下一步')
p.write_text(s,encoding='utf-8')
for path in list((root/'code').glob('*.py'))+[p]:ast.parse(path.read_text(encoding='utf-8-sig'))
print('audit corrected before formal freeze; syntax PASS')
