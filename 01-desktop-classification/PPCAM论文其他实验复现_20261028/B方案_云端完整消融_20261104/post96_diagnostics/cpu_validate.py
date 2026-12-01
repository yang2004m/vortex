from pathlib import Path
import sys,importlib.util,json
root=Path(__file__).resolve().parent.parent
p=root/'post96_diagnostics/diagnose_remaining.py'
compile(p.read_text(encoding='utf-8'),str(p),'exec')
sys.path.insert(0,str(root/'aurora_b_cloud'))
spec=importlib.util.spec_from_file_location('post96_cpu_validation',p)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
m.PKG=root/'aurora_b_cloud';m.OUT=root/'post96_diagnostics/cpu_validation_v1';m.OUT.mkdir(exist_ok=False)
m.status=lambda **kw:None;m.event=lambda *a,**kw:None
policy={'manifest_sha256':m.sha(m.PKG/'data/manifest.json'),'targets_sha256':m.sha(m.PKG/'data/targets.npz')}
m.write(m.OUT/'frozen_diagnostic_policy.json',policy)
rows=m.read(m.PKG/'data/manifest.json');m.coordinate_check(rows,policy);pairs=m.make_pairs(rows,policy)
result={'status':'PASS','syntax':'PASS','coordinate':m.read(m.OUT/'coordinate_roundtrip.json'),'paired_images':len(pairs),'optimizer_updates':0,'model_forwards':0,'code_sha256':m.sha(p)}
m.write(m.OUT/'selfcheck_receipt.json',result)
print(json.dumps(result))
