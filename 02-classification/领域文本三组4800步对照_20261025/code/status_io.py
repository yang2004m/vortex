from pathlib import Path
import json,os,time
R=Path(__file__).resolve().parents[1]
def publish(status):
 row=dict(status);row['observed_unix']=time.time()
 with (R/'results/state_journal.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
