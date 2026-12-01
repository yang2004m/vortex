from pathlib import Path
import ast,json,hashlib,datetime
root=Path(__file__).resolve().parent.parent
path=root/'review/finish_after_visual.py';ast.parse(path.read_text(encoding='utf-8-sig'));out={'files':[{'path':path.relative_to(root).as_posix(),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}],'training_binding_sha256':hashlib.sha256((root/'binding.json').read_bytes()).hexdigest(),'scope':'post-training reports and manifest only; requires actual six visual observations and all four phases exit0','time':datetime.datetime.now(datetime.timezone.utc).isoformat()};(root/'review/postprocess_binding.json').write_text(json.dumps(out,indent=2),encoding='utf-8');print('finalization helper separately signed')
