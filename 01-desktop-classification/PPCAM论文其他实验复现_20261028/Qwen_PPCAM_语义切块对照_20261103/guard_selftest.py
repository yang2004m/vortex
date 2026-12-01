"""Regression: verified WPS renderer may share; actual/unresolved compute stays blocked."""
import os,copy,ntpath
from common import ROOT,write,utc
from vendor.runtime_original import verified_wps_renderer,may_share_gpu

def main():
    v={'Name':'promecefpluginhost.exe','Path':ntpath.join(os.environ['LOCALAPPDATA'],'Kingsoft','WPS Office','12.1.0.29161','office6','promecefpluginhost.exe'),
        'CommandLine':'"wps renderer" --type=gpu-process --lang=zh-CN','Signature':'Valid',
        'Signer':'CN="Zhuhai Kingsoft Office Software Co., Ltd.", O="Zhuhai Kingsoft Office Software Co., Ltd.", C=CN'}
    assert verified_wps_renderer(v) and may_share_gpu({'type':'C+G'},v)
    cases=[]
    for key,value in [('Path',r'C:\Temp\promecefpluginhost.exe'),('Signature','NotSigned'),('Signer','CN=Someone Else'),
        ('CommandLine','--type=utility'),('CommandLine','--type=gpu-process-spoof'),('Name','python.exe')]:
        bad=copy.deepcopy(v);bad[key]=value;assert not may_share_gpu({'type':'C+G'},bad);cases.append(key+'='+value)
    assert not may_share_gpu({'type':'C'},v)
    assert not may_share_gpu({'type':'C+G'},{})
    assert not may_share_gpu({'type':'C'},{'Name':'python.exe'})
    assert may_share_gpu({'type':'C+G'},{'Name':'chrome.exe'})
    write(ROOT/'checks/gpu_guard_selftest.json',{'status':'PASS','utc':utc(),'verified_wps_cg_accepted':True,
        'negative_cases':cases+['pure compute C','unresolved C+G','python C'],'model_forwards':0,'updates':0})
    print('GPU GUARD POLICY SELFTEST PASS; no model or GPU training',flush=True)

if __name__=='__main__':main()
