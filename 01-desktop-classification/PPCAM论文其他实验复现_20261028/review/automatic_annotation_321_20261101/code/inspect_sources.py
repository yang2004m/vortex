"""Read-only discovery of the user-reviewed image pool; no inference or DB mutations."""
from pathlib import Path
import json
import sqlite3

db = Path('D:/classification/双模型人工审核标注_20261024/state/annotations.sqlite3')
connection = sqlite3.connect(db.as_uri()+'?mode=ro', uri=True)
connection.execute('PRAGMA query_only=ON')
connection.row_factory = sqlite3.Row
tables = connection.execute("SELECT name,sql FROM sqlite_master WHERE type='table'").fetchall()
out = {"database": str(db), "tables": []}
for table in tables:
    name = table['name']
    out['tables'].append({"name": name, "schema": table['sql'],
                          "rows": [dict(row) for row in connection.execute('SELECT * FROM "'+name.replace('"','""')+'" LIMIT 1') ]})
connection.close()
index = json.loads(Path('D:/classification/双模型人工审核标注_20261024/data/source_index.json').read_text(encoding='utf-8-sig'))
out['index_type'] = type(index).__name__
out['index_sample'] = index[:1] if isinstance(index,list) else {k: (v[:1] if isinstance(v,list) else v) for k,v in list(index.items())[:5]}
print(json.dumps(out, ensure_ascii=False, indent=2))
