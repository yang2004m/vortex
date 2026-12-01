"""Append-only, schema-validated generation with bounded retries and optional batching."""
import json,time
from collections import defaultdict
from generation.validate_caption import parse_json,validate
from hvrg_utils.protocol import PROTOCOL,digest

FORMAT_RETRY = ("\nFormatting retry: Return exactly one JSON object with every field required above. "
                "Do not nest or omit the required fields. Keep the description a non-empty factual sentence. "
                "Use JSON null for non-description observations that cannot be resolved; do not invent a "
                "positive or negative visual claim to fill a field. Return no Markdown or commentary.")


def run_requests(requests,wrapper,path,generation,evaluation):
    path.parent.mkdir(parents=True,exist_ok=True);history={}
    requested_keys={meta['key'] for meta,_,_ in requests}
    if path.exists():
        with path.open(encoding='utf-8') as f:
            for line in f:
                if not line.strip():continue
                row=json.loads(line)
                if row.get('protocol')!=PROTOCOL:raise ValueError('Legacy generation history')
                history.setdefault(row['key'],[]).append(row)
    valid={}
    for key,attempts in history.items():
        row=next((r for r in reversed(attempts) if r.get('parse_success') and r.get('schema_success')),None)
        if row is not None:valid[key]=row
    cap=int(generation.get('max_retries',1))+1
    batch=int(generation.get('batch_size',1)) if hasattr(wrapper,'generate_many') else 1
    if batch<1:raise ValueError('batch_size must be positive')
    def infer(items,limit):
        try:
            return wrapper.generate_many(items,max_new_tokens=limit) if batch>1 else [wrapper.generate(images,prompt,max_new_tokens=limit) for images,prompt in items]
        except Exception as error:
            # Reduce batch size only, retaining the pixels, prompts and token budget.
            if len(items)>1 and ('out of memory' in str(error).lower() or type(error).__name__=='OutOfMemoryError'):
                import torch
                if torch.cuda.is_available():torch.cuda.empty_cache()
                middle=len(items)//2
                return infer(items[:middle],limit)+infer(items[middle:],limit)
            raise
    while True:
        groups=defaultdict(list)
        for request in requests:
            meta,_,_=request;key=meta['key'];attempts=history.setdefault(key,[])
            if key not in valid and len(attempts)<cap:groups[(len(attempts),meta['kind'])].append(request)
        if not groups:break
        for (number,kind),pending in groups.items():
            limit=int(generation['max_new_tokens'] if number==0 else generation['retry_max_new_tokens'])
            for start in range(0,len(pending),batch):
                chunk=pending[start:start+batch]
                effective_prompts=[prompt+(FORMAT_RETRY if number>0 else '') for _,_,prompt in chunk]
                items=[(build(),prompt) for (_,build,_),prompt in zip(chunk,effective_prompts)]
                outputs=infer(items,limit)
                if len(outputs)!=len(chunk):raise ValueError('Model output count does not match input batch')
                with path.open('a',encoding='utf-8') as f:
                    for (meta,_,_),out,effective_prompt in zip(chunk,outputs,effective_prompts):
                        obj,ok,error=parse_json(out['text']);quality=validate(obj,meta['kind'],evaluation)
                        row={**meta,**out,**quality,'protocol':PROTOCOL,'raw_response':out['text'],'raw_response_path':str(path),'parsed':obj,'parse_success':ok,'parse_error':error,'attempt':number+1,'model_identity':wrapper.identity,
                             'effective_prompt':effective_prompt,'retry_prompt_version':'format_only_v1' if number>0 else 'initial',
                             'attempt_input_sha256':digest(dict(request_key=meta['key'],prompt=effective_prompt,max_new_tokens=limit,model=wrapper.identity))}
                        f.write(json.dumps(row,ensure_ascii=False)+'\n');history[meta['key']].append(row)
                        if ok and quality['schema_success']:valid[meta['key']]=row
                del items,outputs
                if start==0 or (start//batch)%20==0 or start+batch>=len(pending):
                    print(json.dumps(dict(kind=kind,attempt=number+1,processed=min(start+batch,len(pending)),pending_in_group=len(pending),valid_cached=len(valid),valid_requested=len(requested_keys & valid.keys()),total_requested=len(requests))),flush=True)
    return [valid.get(meta['key'],history[meta['key']][-1]) for meta,_,_ in requests]


def flatten(row):
    raw={k:v for k,v in row.items() if k not in ('parsed','text')}
    for key,value in row['parsed'].items():
        if key not in raw:raw[key]=json.dumps(value,ensure_ascii=False) if isinstance(value,(list,dict)) else value
    return raw
