from common import *
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def verify_binding():
 b=read(ROOT/'binding.json')
 for e in b['files']:
  p=Path(e['path']);assert p.is_file() and p.stat().st_size==e['bytes'] and sha(p)==e['sha256'],str(p)
 return sha(ROOT/'binding.json')
