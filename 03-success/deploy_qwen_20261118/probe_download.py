import concurrent.futures, time, requests
urls=[
'https://hf-mirror.com/Qwen/Qwen3-VL-8B-Instruct/resolve/main/model-00001-of-00004.safetensors',
'https://modelscope.cn/models/Qwen/Qwen3-VL-8B-Instruct/resolve/master/model-00001-of-00004.safetensors']
def probe(url):
    t=time.time(); n=0
    try:
        with requests.get(url,headers={'Range':'bytes=0-10485759'},stream=True,timeout=(10,15)) as r:
            for chunk in r.iter_content(1024*256):
                n+=len(chunk)
                if n>=10485760:break
            print(url,r.status_code,n,round(time.time()-t,2),flush=True)
    except Exception as e: print(url,type(e).__name__,str(e),flush=True)
with concurrent.futures.ThreadPoolExecutor(2) as p:list(p.map(probe,urls))
