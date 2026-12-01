"""Append-only raw attempts. Failed/schema-incomplete records are never valid cache hits."""
import json
from generation.validate_caption import parse_json,validate
from hvrg_utils.protocol import PROTOCOL


def run_requests(requests,wrapper,path,generation,evaluation):
    path.parent.mkdir(parents=True,exist_ok=True)
    history={}
    if path.exists():
        with path.open(encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    row=json.loads(line)  # corruption is not silently ignored
                    if row.get('protocol')!=PROTOCOL:raise ValueError('Legacy generation history')
                    history.setdefault(row['key'],[]).append(row)
    results=[]
    for request in requests:
        meta,build_images,prompt=request
        attempts=history.setdefault(meta['key'],[])
        valid=next((r for r in reversed(attempts) if r.get('parse_success') and r.get('schema_success')),None)
        if valid is None:
            for number in range(len(attempts),int(generation.get('max_retries',1))+1):
                limit=int(generation['max_new_tokens'] if number==0 else generation['retry_max_new_tokens'])
                out=wrapper.generate(build_images(),prompt,max_new_tokens=limit)
                obj,ok,error=parse_json(out['text']);quality=validate(obj,meta['kind'],evaluation)
                row={**meta,**out,**quality,'protocol':PROTOCOL,'raw_response':out['text'],
                     'raw_response_path':str(path),'parsed':obj,'parse_success':ok,'parse_error':error,
                     'attempt':number+1,'model_identity':wrapper.identity}
                with path.open('a',encoding='utf-8') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
                attempts.append(row)
                if ok and quality['schema_success']:valid=row;break
        results.append(valid if valid is not None else attempts[-1])
    return results


def flatten(row):
    raw={k:v for k,v in row.items() if k not in ('parsed','text')}
    for key,value in row['parsed'].items():
        # Untrusted generated fields cannot overwrite provenance or quality fields.
        if key not in raw:raw[key]=json.dumps(value,ensure_ascii=False) if isinstance(value,(list,dict)) else value
    return raw
