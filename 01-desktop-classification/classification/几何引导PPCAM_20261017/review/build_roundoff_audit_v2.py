"""Preserve v1 records and derive v2 independent audits, never runtime code."""
from pathlib import Path
import hashlib

R = Path(__file__).resolve().parent
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
original = R / 'audit_geometry_results.py'
assert sha(original) == 'dfdaedfa3d3d7e5b85a7b7580a15e0b4c85739150bab845d610e7200db2bee91'
source = original.read_text(encoding='utf-8')
for name in ('p2_numeric_acceptance.json', 'bilinear_roundoff_investigation.json'):
    p=R/name; backup=R/(p.stem+'_v1_failure'+p.suffix)
    if backup.exists(): assert backup.read_bytes()==p.read_bytes()
    else: backup.write_bytes(p.read_bytes())

old = "close(resized,expected,name+' bilinear '+identifier+' '+mapname,atol=3e-7,rtol=2e-6); COUNTS['map_reconstructions']+=1"
new = """if not np.allclose(resized,expected,atol=3e-7,rtol=2e-6):
                    # Runtime uses deterministic CUDA's linear decomposition.
                    # CPU C++ interpolation is a distinct FP32 arithmetic path.
                    # Preserve the strict CPU threshold; require an exact same-
                    # runtime CUDA reproduction for any exceptional array.
                    torch.use_deterministic_algorithms(bool(config['deterministic']))
                    with torch.inference_mode():
                        device_expected=torch.nn.functional.interpolate(torch.from_numpy(native)[None,None].to(config['device']),size=(440,440),mode='bilinear',align_corners=False)[0,0].cpu().numpy()
                    check(np.array_equal(resized,device_expected),name+' exact deterministic CUDA bilinear '+identifier+' '+mapname)
                    norm_cpu=np.zeros_like(expected) if expected.max()<=expected.min() else (expected-float(expected.min()))/(float(expected.max())-float(expected.min()))
                    check(np.array_equal(norm_cpu>=.2,normalized>=.2),name+' CPU/GPU threshold parity '+identifier+' '+mapname)
                    DETAIL.setdefault('cpu_cuda_interpolation_rechecks',[]).append(dict(name=name,case=identifier,map=mapname,npz_sha256=sha(npz),cpu_atol=3e-7,cpu_rtol=2e-6,cuda_exact_saved_equal=bool(np.array_equal(resized,device_expected)),threshold_masks_exact=bool(np.array_equal(norm_cpu>=.2,normalized>=.2)),model_inference=False,deterministic=bool(config['deterministic'])))
                else:
                    check(True,name+' CPU bilinear '+identifier+' '+mapname)
                COUNTS['map_reconstructions']+=1"""
assert source.count(old)==1
source=source.replace(old,new)
source=source.replace("cpu_only=True,training=False,inference=False,source_or_result_mutations=False", "cpu_only=not bool(DETAIL.get('cpu_cuda_interpolation_rechecks')),single_array_cuda_interpolation_only=bool(DETAIL.get('cpu_cuda_interpolation_rechecks')),training=False,inference=False,source_or_result_mutations=False")
target=R/'audit_geometry_results_v2.py'
assert not target.exists()
target.write_text(source,encoding='utf-8')

old_path=R/'investigate_bilinear_roundoff.py'
text=old_path.read_text(encoding='utf-8')
text=text.replace('torch.set_num_threads(2)', 'torch.set_num_threads(2)\ntorch.use_deterministic_algorithms(True)')
text=text.replace("'bilinear_roundoff_investigation.json'", "'bilinear_roundoff_investigation_v2.json'")
text=text.replace("gpu_exact_saved_equal=", "deterministic_algorithms=True, torch_functional_path=str(Path(F.__file__).resolve()), torch_functional_sha256=audit.sha(F.__file__), gpu_exact_saved_equal=")
text=text.replace("Exact same CUDA operator applied", "Exact same deterministic CUDA decomposition operator applied")
target=R/'investigate_bilinear_roundoff_v2.py'
assert not target.exists()
target.write_text(text,encoding='utf-8')
print('Preserved v1 and created independent review v2 scripts.')
