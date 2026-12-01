import argparse, json, sys, time
from pathlib import Path
import torch
from PIL import Image
ROOT = Path('/root/autodl-tmp/qwen')
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['instruct','embedding'], required=True)
    parser.add_argument('--image', default=str(ROOT/'test_vortex.png'))
    parser.add_argument('--text', default='暗背景上有一条弯曲的极光亮带，局部出现回折。')
    args=parser.parse_args()
    torch.set_num_threads(8)
    torch.cuda.reset_peak_memory_stats()
    t=time.time()
    if args.mode=='instruct':
        from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
        path=ROOT/'models/Qwen3-VL-8B-Instruct'
        model=Qwen3VLForConditionalGeneration.from_pretrained(path, dtype=torch.bfloat16, device_map='cuda', attn_implementation='sdpa').eval()
        processor=AutoProcessor.from_pretrained(path, min_pixels=4096, max_pixels=512*512)
        messages=[{'role':'user','content':[{'type':'image','image':Image.open(args.image).convert('RGB')},{'type':'text','text':'请用中文描述图中可见的极光亮带形态和空间走向。仅描述可见结构，不推断运动方向。'}]}]
        inputs=processor.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors='pt').to('cuda')
        with torch.inference_mode():
            output=model.generate(**inputs,max_new_tokens=160,do_sample=False)
        result={'mode':args.mode,'text':processor.decode(output[0,inputs.input_ids.shape[1]:],skip_special_tokens=True),'input_tokens':inputs.input_ids.shape[1]}
    else:
        sys.path.insert(0,str(ROOT/'models/Qwen3-VL-Embedding-2B'))
        from scripts.qwen3_vl_embedding import Qwen3VLEmbedder
        model=Qwen3VLEmbedder(model_name_or_path=str(ROOT/'models/Qwen3-VL-Embedding-2B'),torch_dtype=torch.bfloat16,attn_implementation='sdpa',max_length=8192,max_pixels=512*512)
        vectors=model.process([{'image':args.image},{'text':args.text},{'image':args.image,'text':args.text}])
        assert vectors.shape==(3,2048), vectors.shape
        assert torch.isfinite(vectors).all()
        norms=vectors.float().norm(dim=-1)
        assert torch.allclose(norms,torch.ones_like(norms),atol=0.02),norms
        result={'mode':args.mode,'shape':list(vectors.shape),'norms':norms.tolist(),'image_text_cosine':float((vectors[0].float()*vectors[1].float()).sum())}
        torch.save(vectors.cpu(),ROOT/'smoke_vectors.pt')
    result.update(seconds=round(time.time()-t,2),peak_gpu_gib=round(torch.cuda.max_memory_allocated()/1024**3,3),torch=torch.__version__,gpu=torch.cuda.get_device_name())
    (ROOT/f'{args.mode}_test.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':main()
