import torch,json
from common import *

history=read('review/previous_attempt.json')
assert history['completed_optimizer_updates']==64 and history['skipped_amp_batches']==1
prior=pathlib.Path(history['root'])/'review/preflight.json'
assert json.loads(prior.read_text(encoding='utf-8'))['synthetic_optimizer_updates']==3
verify_binding();seed(26)
# A deliberate overflow verifies that GradScaler backoff performs NO optimizer
# update. This is not a fourth successful synthetic optimization step.
p=torch.nn.Parameter(torch.tensor([1.],device=DEVICE))
opt=torch.optim.SGD([p],lr=.1);scaler=torch.amp.GradScaler('cuda')
value=p.square().sum();scaler.scale(value).backward();p.grad.fill_(float('inf'))
before=p.detach().clone();old=scaler.get_scale();scaler.step(opt);scaler.update()
assert scaler.get_scale()<old and torch.equal(p.detach(),before) and not opt.state
enc=TextImageEncoder();t,counts=enc.texts(read('data/text_conditions.json')['packs'])
assert all(torch.isfinite(v).all() for v in t.values())
with torch.no_grad():z=enc.images([Image.new('RGB',(64,64),'gray')])
assert z.shape==(1,512) and torch.isfinite(z).all()
dump('review/preflight.json',dict(state='PASS',time=now(),binding_sha256=verify_binding(),synthetic_optimizer_updates=3,additional_successful_optimizer_updates=0,synthetic_overflow_attempts=1,synthetic_overflow_optimizer_updates=0,real_optimizer_updates=0,generations=0,tokens_by_clause=counts,prior_three_fixtures=str(prior),same_data_optimizer_learning_rate_and_dynamic_scaler=True,repair='Retry same failed AMP batch with restored RNG and augmentation states; record every overflow, increment step/scheduler only after actual optimizer completion',bitwise_replay_claim=False),exclusive=True)
print(json.dumps(dict(state='RECOVERY_PREFLIGHT_PASS',successful_synthetic_updates_cumulative=3,additional_successful_updates=0,overflow_fixture_attempts=1,overflow_fixture_updates=0)),flush=True)
