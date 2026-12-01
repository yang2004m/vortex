"""CPU, forward/backward only. No optimizer creation or update."""
from pathlib import Path
import hashlib
import importlib.util
import json
import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


spec = importlib.util.spec_from_file_location("reviewed_model", ROOT / "code/model.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
torch.set_num_threads(2)
torch.manual_seed(7919)
with np.load(ROOT / "data/train.npz", allow_pickle=False) as source:
    batch = {k: torch.from_numpy(source[k][:4].copy()) for k in source.files}
model = mod.GroupingTransformer().cpu().eval()
before = {k: v.clone() for k, v in model.state_dict().items()}
output = model(batch["x"], batch["valid"])
z = output["member_logits"]
marked = batch["valid"] & (batch["x"][..., 24] > .5)
assert torch.equal(output["class_logits"], z.masked_select(marked).reshape(4, 2))
class_manual = torch.stack([
    F.softplus(output["class_logits"][i, v]) - batch["cls"][i, v] * output["class_logits"][i, v]
    for i in range(4) for v in range(2)
]).mean()
member_manual = torch.stack([
    ((F.softplus(z[i, v]) - batch["target"][i, v] * z[i, v]) * batch["weight"][i, v]).sum()
    / batch["weight"][i, v].sum()
    for i in range(4) for v in range(2)
]).mean()
pair_families = []
for i in range(4):
    changed, stable = [], []
    for private_id in range(18):
        loc = [int(torch.nonzero(batch["main_id"][i, v] == private_id)[0, 0]) for v in range(2)]
        difference = z[i, 1, loc[1]] - z[i, 0, loc[0]]
        sign = float(batch["target"][i, 1, loc[1]] - batch["target"][i, 0, loc[0]])
        if sign:
            changed.append(F.softplus(2. - sign * difference))
        else:
            abs_diff = difference.abs()
            stable.append(torch.where(abs_diff < 1., .5 * difference.square(), abs_diff - .5))
    assert len(changed) == 2 and len(stable) == 16
    pair_families.append(.5 * (torch.stack(changed).mean() + torch.stack(stable).mean()))
pair_manual = torch.stack(pair_families).mean()
actual = {arm: mod.compute_losses(output, batch, arm) for arm in "ABC"}
expected = {"A": class_manual, "B": class_manual + member_manual,
            "C": class_manual + member_manual + .25 * pair_manual}
differences = {a: float(abs(actual[a]["total"] - expected[a]).detach()) for a in "ABC"}
assert max(differences.values()) < 2e-6
params = list(model.parameters())
grads = {}
for arm in "ABC":
    grad = torch.autograd.grad(actual[arm]["total"], params, retain_graph=True)
    assert all(torch.isfinite(g).all() for g in grad)
    grads[arm] = torch.cat([g.reshape(-1) for g in grad])
extra_gradient_l1 = float((grads["C"] - grads["B"]).abs().sum())
assert extra_gradient_l1 > 0
permutation = torch.randperm(batch["x"].shape[-2])
with torch.no_grad():
    permuted = model(batch["x"][:, :, permutation], batch["valid"][:, :, permutation])
inverse = torch.argsort(permutation)
equivariance_error = float((output["member_logits"].detach() - permuted["member_logits"][:, :, inverse]).abs().max())
assert equivariance_error < 2e-5
assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
result = dict(status="PASS", device="cpu", families=4, optimizer_updates=0,
              author_model_sha256=sha(ROOT / "code/model.py"), protocol_sha256=sha(ROOT / "protocol.json"),
              script_sha256=sha(__file__), total_loss_absolute_differences=differences,
              independently_recomputed_pair=float(pair_manual.detach()),
              C_minus_B_gradient_l1=extra_gradient_l1,
              token_permutation_equivariance_max_error=equivariance_error,
              member_head_is_only_class_readout=True, model_state_unchanged=True)
target = ROOT / "review/independent_preflight_loss_check.json"
assert not target.exists()
target.write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result, indent=2))
