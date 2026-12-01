"""Read-only WDDM process guard with path/signature-verified Microsoft desktop tools."""
from pathlib import Path
import json,shutil,subprocess,xml.etree.ElementTree as ET
from pipeline import classify_gpu_processes
from common import SOURCE_EXPERIMENT,utc

EXTRA={'powertoys.exe','powertoys.alwaysontop.exe','powertoys.advancedpaste.exe',
       'powertoys.colorpickerui.exe','powertoys.fancyzones.exe','powertoys.peek.ui.exe',
       'powertoys.powerlauncher.exe','powertoys.settings.exe','microsoft.cmdpal.ui.exe'}

def gpu_idle_guard():
    if (SOURCE_EXPERIMENT/'active_run.lock').exists():raise RuntimeError('Original run lock exists')
    r=subprocess.run([shutil.which('nvidia-smi'),'-q','-x'],capture_output=True,text=True,timeout=20)
    if r.returncode:raise RuntimeError('NVIDIA process inventory unavailable')
    processes=[{'pid':int(p.findtext('pid')),'type':p.findtext('type','unknown')} for p in ET.fromstring(r.stdout).findall('.//processes/process_info')]
    cmd="Get-CimInstance Win32_Process | ForEach-Object { $taskSig=$null; if ($_.Name -like 'PowerToys*' -or $_.Name -eq 'Microsoft.CmdPal.UI.exe') { if ($_.ExecutablePath) { $taskSig=Get-AuthenticodeSignature -LiteralPath $_.ExecutablePath } }; [pscustomobject]@{ProcessId=$_.ProcessId;Name=$_.Name;Path=$_.ExecutablePath;Signature=if($taskSig){$taskSig.Status.ToString()}else{''};Signer=if($taskSig -and $taskSig.SignerCertificate){$taskSig.SignerCertificate.Subject}else{''}} } | ConvertTo-Json -Compress"
    r=subprocess.run([shutil.which('powershell.exe'),'-NoProfile','-NonInteractive','-Command',cmd],capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=40)
    if r.returncode:raise RuntimeError('Read-only CIM/signature inventory unavailable; no worker launch')
    records=json.loads(r.stdout);byid={int(x['ProcessId']):x for x in records}
    accepted,blocked=classify_gpu_processes(processes,{k:v['Name'] for k,v in byid.items()})
    remaining=[]
    for p in blocked:
        r=byid.get(p['pid'],{});name=r.get('Name','').lower();path=r.get('Path','').lower()
        path_ok=path.startswith('c:\\program files\\powertoys\\') or (name=='microsoft.cmdpal.ui.exe' and path.startswith('c:\\program files\\windowsapps\\microsoft.commandpalette_'))
        if p['type']=='C+G' and name in EXTRA and path_ok and r.get('Signature')=='Valid' and 'CN=Microsoft Corporation,' in r.get('Signer',''):
            accepted.append({**p,'classification':'signed_microsoft_desktop_tool','verified_identity':r})
        else:remaining.append(p)
    if remaining:raise RuntimeError('Compute/unresolved GPU processes: '+json.dumps(remaining))
    return {'utc':utc(),'method':'NVIDIA XML + read-only CIM; added desktop tools require exact name, installed path, valid Microsoft signature',
            'accepted_desktop_processes':accepted,'blocked_compute_processes':remaining}
