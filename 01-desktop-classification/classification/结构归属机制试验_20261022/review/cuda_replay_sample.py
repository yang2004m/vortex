"""Same-GPU/mode final replay, first16 families per split, zero updates."""
from pathlib import Path
import os
import sys
import json
import hashlib
import traceback
import numpy as np
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT/'code'))
from model import GroupingTransformer


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def state_sha(model):
    h = hashlib.sha256()
    for key, tensor in sorted(model.state_dict().items()):
        array = tensor.detach().cpu().contiguous().numpy()
        h.update(key.encode('utf-8')); h.update(str(array.dtype).encode('ascii'))
        h.update(str(array.shape).encode('ascii')); h.update(array.tobytes())
    return h.hexdigest()


def main():
    output = dict(status='RUNNING', scope='First16 families/both views of all six splits for all9finals; not full inference replay',
                  optimizer_updates=0, script_sha256=sha(Path(__file__)),
                  predefined_max_logit_error=1e-6, records=[])
    destination = ROOT/'review/cuda_replay_sample.json'
    assert not destination.exists()
    try:
        assert read(ROOT/'results/launcher_exit_73188.json')['exit_code'] == 0
        assert read(ROOT/'results/pipeline_status.json')['committed_updates'] == 9000
        binding = read(ROOT/'results/binding.json')
        for rel, digest in binding['files'].items():
            assert sha(ROOT/rel) == digest
        protocol = read(ROOT/'protocol.json')
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        torch.set_float32_matmul_precision('highest')
        torch.set_num_threads(4)
        output.update(binding_sha256=sha(ROOT/'results/binding.json'),
                      torch_version=torch.__version__, cuda_runtime=torch.version.cuda,
                      gpu=torch.cuda.get_device_name(), batch_families=16,
                      dtype='float32', mode='eval + no_grad, math SDP, TF32 off')
        for seed in protocol['train']['seeds']:
            for arm in protocol['train']['arms']:
                run = ROOT/'results/runs'/arm/f'seed_{seed}'
                meta = read(run/'prediction_metadata.json')
                checkpoint_path = run/'final1000.pt'
                assert sha(checkpoint_path) == meta['checkpoint_sha256']
                assert sha(run/'test_predictions.npz') == meta['predictions_sha256']
                checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
                model = GroupingTransformer(protocol['model']).to(device='cuda', dtype=torch.float32).eval()
                model.load_state_dict(checkpoint['model'], strict=True)
                assert state_sha(model) == checkpoint['final_state_sha256']
                with np.load(run/'test_predictions.npz', allow_pickle=False) as cache:
                    for split in meta['splits']:
                        path = ROOT/'data'/(split+'.npz')
                        with np.load(path, allow_pickle=False) as data:
                            x = data['x'][:16].copy(); valid = data['valid'][:16].copy()
                        with torch.no_grad():
                            out = model(torch.from_numpy(x).cuda(), torch.from_numpy(valid).cuda())
                        logits = out['member_logits'].cpu().numpy()
                        cls = out['class_logits'].cpu().numpy()
                        probs = torch.from_numpy(logits).sigmoid().numpy()
                        z0 = cache[split+'__member_logits'][:16]
                        c0 = cache[split+'__class_logits'][:16]
                        p0 = cache[split+'__member_prob'][:16]
                        error = max(float(np.max(np.abs(logits-z0))), float(np.max(np.abs(cls-c0))))
                        record = dict(arm=arm, seed=seed, split=split,
                                      families=len(x), input_sha256=hashlib.sha256(x.tobytes()+valid.tobytes()).hexdigest(),
                                      checkpoint_sha256=sha(checkpoint_path), max_logit_error=error,
                                      max_probability_error=float(np.max(np.abs(probs-p0))),
                                      member_decision_flips=int(np.sum((logits>=0)!=(z0>=0))),
                                      class_decision_flips=int(np.sum((cls>=0)!=(c0>=0))))
                        output['records'].append(record)
                        assert error <= output['predefined_max_logit_error'], record
                        assert record['member_decision_flips'] == record['class_decision_flips'] == 0
                assert state_sha(model) == checkpoint['final_state_sha256'], 'Model state mutated'
                del model
                torch.cuda.empty_cache()
        output.update(status='PASS', checked_split_final_records=len(output['records']),
                      maximum_logit_error=max(r['max_logit_error'] for r in output['records']),
                      all_final_states_unchanged=True)
    except BaseException:
        output.update(status='FAIL', traceback=traceback.format_exc())
        raise
    finally:
        destination.write_text(json.dumps(output, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in output.items() if k != 'records'}, indent=2))


if __name__ == '__main__':
    main()
