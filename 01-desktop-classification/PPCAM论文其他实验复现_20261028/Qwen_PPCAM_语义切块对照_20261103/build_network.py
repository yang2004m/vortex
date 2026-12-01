"""Create an explicitly diff-bound copy; never alter the completed experiment."""
import difflib
from common import ROOT,write,sha
src=ROOT/'vendor/network_original.py';original=src.read_text(encoding='utf-8');text=original
text=text.replace('def forward(self,f):','def forward(self,f,valid_override=None):')
text=text.replace('box=self.geom.box(h);valid=valid_grid(f.device)','box=self.geom.box(h);valid=valid_grid(f.device) if valid_override is None else valid_override')
text=text.replace("'objectness':obj,'boxes':box", "'semantic_map':m,'objectness':obj,'boxes':box")
assert text!=original and text.count('valid_override')==3
(ROOT/'network.py').write_text(text,encoding='utf-8')
(ROOT/'vendor/network.diff').write_text(''.join(difflib.unified_diff(original.splitlines(True),text.splitlines(True),fromfile='old/network.py',tofile='new/network.py')),encoding='utf-8')
write(ROOT/'checks/network_preparation.json',{'original_sha256':sha(src),'new_sha256':sha(ROOT/'network.py'),
    'changes':['optional all-valid square-crop mask; full-image default unchanged','expose same semantic map for aligned-region CE'],
    'parameter_keys_changed':False,'new_optimization':0})
