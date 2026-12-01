from pathlib import Path
root=Path(__file__).resolve().parent.parent;src=root.parent/'视觉投影适配对照_20261023'
s=(src/'code/evaluate.py').read_text(encoding='utf-8').replace('vision_merger_sft60','boundary_only');(root/'code/evaluate.py').write_text(s,encoding='utf-8')
s=(src/'code/driver.py').read_text(encoding='utf-8');s=s.replace("('local_audit','review/audit_results.py',900)","('mechanism','code/mechanism.py',900),('local_audit','review/audit_results.py',900)");(root/'code/driver.py').write_text(s,encoding='utf-8')
import ast
for p in (root/'code').glob('*.py'):ast.parse(p.read_text(encoding='utf-8-sig'))
print('formal training/evaluation/driver prepared; no formal optimizer update performed')
