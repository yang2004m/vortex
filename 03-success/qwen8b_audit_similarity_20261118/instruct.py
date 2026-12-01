import argparse,gc,json,os,time,traceback
from pathlib import Path
import torch
from PIL import Image
from transformers import AutoProcessor,Qwen3VLForConditionalGeneration

ROOT=Path(__file__).resolve().parent
MODEL='/root/autodl-tmp/qwen/models/Qwen3-VL-8B-Instruct'
PROMPT='这是单帧全天空极光相机图像。请只根据可见像素，用中文写2至4句、约80至160字的形态描述：说明主要亮带的位置和空间延展、局部弯折或回返、亮带之间的相对位置及连接关系。可以描述图中实际可见的结构，不必覆盖所有项目；连接不清楚时明确说明，不补出被裁剪或模糊遮住的结构。方向仅指画面空间走向，不推断运动、地理方位或物理成因。不要预设存在涡旋，不输出类别标签、框坐标或JSON。'
def load_records(path):
    if not path.exists():return {}
    return {r['id']:r for line in path.read_text(encoding='utf-8').splitlines() if line.strip() for r in [json.loads(line)]}
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--limit',type=int);parser.add_argument('--batch-size',type=int,default=16);args=parser.parse_args()
    torch.set_num_threads(12);torch.manual_seed(42)
    manifest=json.loads((ROOT/'manifest.json').read_text(encoding='utf-8'));jobs=manifest['jobs']
    if args.limit:jobs=jobs[:args.limit]
    dest=ROOT/'generated.jsonl';existing=load_records(dest)
    todo=[j for j in jobs if j['id'] not in existing or existing[j['id']].get('status')!='ok']
    (ROOT/'generation_config.json').write_text(json.dumps({'model':MODEL,'dtype':'bfloat16','attention':'sdpa','prompt':PROMPT,'batch_size':args.batch_size,'max_new_tokens':256,'retry_max_new_tokens':512,'max_pixels':512*512,'min_pixels':4096,'seed':42,'reference_text_exposed_to_model':False},ensure_ascii=False,indent=2),encoding='utf-8')
    if not todo:print('ALL_GENERATED');return
    print('LOADING',len(todo),flush=True)
    model=Qwen3VLForConditionalGeneration.from_pretrained(MODEL,dtype=torch.bfloat16,device_map='cuda',attn_implementation='sdpa').eval()
    processor=AutoProcessor.from_pretrained(MODEL,min_pixels=4096,max_pixels=512*512,padding_side='left')
    def generate(batch,max_tokens=256):
        images=[Image.open(ROOT/j['asset']).convert('RGB') for j in batch]
        messages=[[{'role':'user','content':[{'type':'image','image':im},{'type':'text','text':PROMPT+(' 当前输入为局部裁剪图。' if j['kind']=='patch' else ' 当前输入为无框整图。')}]}] for im,j in zip(images,batch)]
        inputs=processor.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors='pt',padding=True).to('cuda')
        t=time.time();torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():output=model.generate(**inputs,max_new_tokens=max_tokens,do_sample=False,temperature=None,top_p=None,top_k=None)
        duration=time.time()-t;peak=torch.cuda.max_memory_allocated()/1024**3
        generated=output[:,inputs.input_ids.shape[1]:]
        eos=model.generation_config.eos_token_id;eos={eos} if isinstance(eos,int) else set(eos)
        texts=processor.batch_decode(generated,skip_special_tokens=True,clean_up_tokenization_spaces=False)
        records=[]
        for j,tokens,text in zip(batch,generated,texts):
            ids=tokens.tolist();ended=any(x in eos for x in ids)
            records.append({'id':j['id'],'text':text.strip(),'status':'ok' if ended and text.strip() else 'truncated','output_tokens':next((i+1 for i,x in enumerate(ids) if x in eos),len(ids)),'batch_seconds':round(duration,3),'batch_size':len(batch),'peak_gpu_gib':round(peak,3),'max_new_tokens':max_tokens})
        del inputs,output,generated
        for im in images:im.close()
        return records
    done=len(jobs)-len(todo);started=time.time()
    with dest.open('a',encoding='utf-8',buffering=1) as out:
        def run(batch):
            nonlocal done
            try:records=generate(batch)
            except torch.cuda.OutOfMemoryError:
                gc.collect();torch.cuda.empty_cache()
                if len(batch)==1:raise
                mid=len(batch)//2;run(batch[:mid]);run(batch[mid:]);return
            for j,r in zip(batch,records):
                if r['status']!='ok':r=generate([j],512)[0]
                out.write(json.dumps(r,ensure_ascii=False)+'\n');done+=1
            out.flush();os.fsync(out.fileno())
            status={'completed':done,'total':len(jobs),'last_ids':[j['id'] for j in batch],'elapsed_seconds':round(time.time()-started,1),'peak_gpu_gib':records[0]['peak_gpu_gib']}
            (ROOT/'progress.json').write_text(json.dumps(status),encoding='utf-8');print(json.dumps(status),flush=True)
        for start in range(0,len(todo),args.batch_size):run(todo[start:start+args.batch_size])
    final=load_records(dest)
    assert all(final[j['id']]['status']=='ok' for j in jobs)
    if not args.limit:(ROOT/'generation.done').touch()
if __name__=='__main__':main()
