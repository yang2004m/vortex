"""Read-only NVIDIA/CIM identity check. No torch import, inference, or training."""
from datetime import datetime
from common import ROOT,write
from pipeline import gpu_idle_guard

if __name__=='__main__':
    result=gpu_idle_guard()
    out=ROOT/'checks'/('gpu_identity_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.json')
    write(out,result)
    print('READ-ONLY GPU IDENTITY CHECK PASS: '+str(out))
    print('Desktop processes distinguished: '+str(len(result['accepted_desktop_processes'])))
    print('New model forwards: 0; formal updates: 0')
