import os,sys,json,subprocess,shutil,xml.etree.ElementTree as ET,time,random,ntpath,re
from pathlib import Path
from common import ROOT,read,write,append,utc,sha,budget
DESKTOP={'explorer.exe','searchhost.exe','startmenuexperiencehost.exe','textinputhost.exe','applicationframehost.exe',
 'shellexperiencehost.exe','snippingtool.exe','notepad.exe','lockapp.exe','shellhost.exe','acrobat.exe','windowsterminal.exe',
 'chatgpt.exe','codex.exe','dwm.exe','chrome.exe','msedge.exe','msedgewebview2.exe','wechatappex.exe','weixin.exe',
 'wechat.exe','qqmusic.exe','taskmgr.exe','v2rayn.exe','dji studio.exe'}

def verified_wps_renderer(v):
    """Observed WPS CEF GPU renderer only; never a name-only compute exception."""
    local=os.environ.get('LOCALAPPDATA','')
    if not local:return False
    root=ntpath.normcase(ntpath.normpath(ntpath.join(local,'Kingsoft','WPS Office')))
    path=ntpath.normcase(ntpath.normpath(v.get('Path') or ''))
    return ((v.get('Name') or '').lower()=='promecefpluginhost.exe'
        and re.fullmatch(re.escape(root)+r'\\\d+(?:\.\d+){3}\\office6\\promecefpluginhost\.exe',path) is not None
        and v.get('Signature')=='Valid'
        and 'CN="Zhuhai Kingsoft Office Software Co., Ltd."' in (v.get('Signer') or '')
        and re.search(r'(?:^|\s)--type=gpu-process(?:\s|$)',v.get('CommandLine') or '') is not None)

def verified_awesun_desktop(v):
    """Verified installed Oray remote-desktop binary, only accepted for C+G below."""
    root=os.environ.get('ProgramFiles','')
    if not root:return False
    expected=ntpath.normcase(ntpath.normpath(ntpath.join(root,'Oray','SunLogin','SunloginClient','flutter','AweSun.exe')))
    path=ntpath.normcase(ntpath.normpath(v.get('Path') or ''))
    signer=v.get('Signer') or ''
    return ((v.get('Name') or '').lower()=='awesun.exe' and path==expected
        and v.get('Signature')=='Valid'
        and 'CN=上海贝锐信息科技股份有限公司,' in signer
        and 'SERIALNUMBER=91310110787862412B,' in signer)

def may_share_gpu(r,v):
    name=(v.get('Name') or '').lower();path=(v.get('Path') or '').lower()
    tool=(name.startswith('powertoys.') or name=='powertoys.exe' or name=='microsoft.cmdpal.ui.exe') and (path.startswith('c:\\program files\\powertoys\\') or path.startswith('c:\\program files\\windowsapps\\microsoft.commandpalette_')) and v.get('Signature')=='Valid' and 'CN=Microsoft Corporation,' in (v.get('Signer') or '')
    return r['type']=='G' or (r['type']=='C+G' and (name in DESKTOP or tool or verified_wps_renderer(v) or verified_awesun_desktop(v)))
def guard():
    x=subprocess.run([shutil.which('nvidia-smi'),'-q','-x'],capture_output=True,text=True,timeout=20,check=True)
    gpu=ET.fromstring(x.stdout);ps=[{'pid':int(p.findtext('pid')),'type':p.findtext('type')} for p in gpu.findall('.//process_info')]
    cmd="[Console]::OutputEncoding=[System.Text.UTF8Encoding]::new($false); Get-CimInstance Win32_Process | ForEach-Object { $sig=$null; if ($_.Name -like 'PowerToys*' -or $_.Name -eq 'Microsoft.CmdPal.UI.exe' -or $_.Name -eq 'promecefpluginhost.exe' -or $_.Name -eq 'AweSun.exe') { if ($_.ExecutablePath) { $sig=Get-AuthenticodeSignature -LiteralPath $_.ExecutablePath } }; [pscustomobject]@{PID=$_.ProcessId;Name=$_.Name;Path=$_.ExecutablePath;CommandLine=if($_.Name -eq 'promecefpluginhost.exe'){$_.CommandLine}else{''};Signature=if($sig){$sig.Status.ToString()}else{''};Signer=if($sig -and $sig.SignerCertificate){$sig.SignerCertificate.Subject}else{''}} } | ConvertTo-Json -Compress"
    p=subprocess.run(['powershell.exe','-NoProfile','-NonInteractive','-Command',cmd],capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=45,check=True)
    rows=json.loads(p.stdout);byid={int(r['PID']):r for r in rows};accepted=[];blocked=[]
    for r in ps:
        v=byid.get(r['pid'],{});name=v.get('Name','').lower();path=(v.get('Path') or '').lower()
        if may_share_gpu(r,v):accepted.append({**r,'name':name,'verified_wps_renderer':verified_wps_renderer(v),'verified_awesun_desktop':verified_awesun_desktop(v)})
        else:blocked.append({**r,'name':name})
    if blocked:raise RuntimeError('GPU compute/unresolved process; no launch: '+json.dumps(blocked))
    return {'utc':utc(),'accepted_desktop':accepted,'blocked':blocked,'method':'NVIDIA XML + read-only CIM/signature'}
def seed(seed):
    import numpy as np,torch
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
def cuda():
    import torch
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; never substitute CPU formal training')
    torch.set_num_threads(2);return torch.device('cuda:0')
def memory():
    import torch
    if torch.cuda.max_memory_allocated()>read(ROOT/'config.json')['max_cuda_gib']*1024**3:raise RuntimeError('CUDA allocation budget')
def run_child(run,label,args,cpu=False):
    check=None if cpu else guard();run=Path(run);log=run/'logs'/f'{label}.log';log.parent.mkdir(exist_ok=True)
    env=os.environ.copy();env.update(PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    if cpu:env['CUDA_VISIBLE_DEVICES']=''
    started=time.time();code=None;proc=None
    with log.open('w',encoding='utf-8') as f:
        proc=subprocess.Popen([sys.executable,'-B',*args],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
        write(run/f'{label}_launch.json',{'pid':proc.pid,'argv':args,'gpu_guard':check,'utc':utc()})
        try:
            with log.open(encoding='utf-8',errors='replace') as reader:
                while True:
                    try:code=proc.wait(timeout=1)
                    except subprocess.TimeoutExpired:pass
                    s=reader.read()
                    if s:print(s,end='',flush=True)
                    if code is not None:break
                    budget(run,started)
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
                try:proc.wait(timeout=20)
                except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=10)
            raise
        finally:write(run/f'{label}_process_exit.json',{'pid':proc.pid,'exit_code':proc.returncode,'durable_wait':proc.returncode is not None,'utc':utc()})
    if code!=0:raise RuntimeError(f'{label} exited{code}; no automatic retry; inspect{log}')

def extract(run):
    import numpy as np,torch
    from PIL import Image,ImageEnhance
    from vendor.models import QwenEncoder
    c=read(ROOT/'config.json');data=read(ROOT/'data/reuse_01/real.json');rows=data['rows']+data['known_box_development']
    out=ROOT/'cache/real';out.mkdir(parents=True,exist_ok=False);dev=cuda();encoder=QwenEncoder(c['model_path'],dev)
    old=read(ROOT.parent/'Qwen与MobileNet_人工框形态对照_20261102/runs/20261102_124204_662985/qwen/encoder_receipt.json')
    assert encoder.receipt['loaded_vision_tensor_sha256']==old['loaded_vision_tensor_sha256']
    write(Path(run)/'real_encoder.json',encoder.receipt);bindings={};count=0;started=time.time()
    tasks=[(r,v) for r in rows for v in ([0,1] if r['split']=='train' else [0])]
    journal=Path(run)/'cache_journal.jsonl'
    for i in range(0,len(tasks),4):
        budget(run,started);batch=tasks[i:i+4];images=[]
        for r,v in batch:
            if sha(r['image'])!=r['image_sha256']:raise RuntimeError('Image changed before encoding')
            im=Image.open(r['image']).convert('RGB')
            if v:im=ImageEnhance.Brightness(im).enhance(1.15)
            images.append(im)
        append(journal,{'event':'encoder_batch_started','images':len(batch),'completed_before':count})
        with torch.no_grad():features=encoder.encode(images,448).cpu().numpy().astype('float16')
        memory()
        for (r,v),a in zip(batch,features):
            p=out/f"{r['id']}_v{v}.npy";np.save(p,a,allow_pickle=False);bindings[str(p)]=sha(p)
        count+=len(batch);append(journal,{'event':'encoder_batch_completed','images':len(batch),'completed':count})
        if count%80==0 and sum(p.stat().st_size for p in out.glob('*.npy'))>c['cache_gib']*1024**3:raise RuntimeError('Cache8GiB budget')
        if i%80==0:print(f'REAL CACHE {count}/{len(tasks)} images',flush=True)
    write(Path(run)/'cache_receipt.json',{'status':'PASS','forward_images':count,'optimization_updates':0,'bindings':bindings,
        'synthetic_encoder_forwards':0,'real_view1':'actual image Brightness1.15 through encoder; not flipped feature cache',
        'encoder':encoder.receipt,'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated()})
    append(journal,{'event':'worker_exit','exit_code':0,'forward_images':count});print(f'REAL CACHE PASS {count}',flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--extract',required=True);a=p.parse_args();extract(a.extract)
