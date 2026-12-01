"""Signed Oray remote desktop exception must not become name-only compute allowlist."""
import copy,os,ntpath
from common import ROOT,read,write,utc
from vendor.runtime_original import verified_awesun_desktop,may_share_gpu

def main():
    actual=read(ROOT/'checks/awesun_identity.json');actual=actual if isinstance(actual,list) else [actual]
    more=read(ROOT/'checks/awesun_identity_reproduced.json');actual+=more if isinstance(more,list) else [more]
    a=next(r for r in actual if r.get('Path') and r.get('Signature')=='Valid')
    assert verified_awesun_desktop(a) and may_share_gpu({'type':'C+G'},a)
    agent=next(r for r in actual if r.get('Path') and '\\agent\\' in r['Path'])
    assert verified_awesun_desktop(agent) and may_share_gpu({'type':'C+G'},agent)
    cases=[]
    for key,value in [('Path',r'C:\Temp\AweSun.exe'),('Path',None),('Signature','NotSigned'),('Signer','CN=Wrong Publisher'),('Name','python.exe')]:
        b=copy.deepcopy(a);b[key]=value;assert not may_share_gpu({'type':'C+G'},b);cases.append(key)
    assert not may_share_gpu({'type':'C'},a)
    assert not may_share_gpu({'type':'C+G'},{'Name':'AweSun.exe'})
    assert not may_share_gpu({'type':'C+G'},{'Name':'python.exe'})
    assert may_share_gpu({'type':'C+G'},{'Name':'chrome.exe'})
    write(ROOT/'checks/guard_policy_selftest.json',{'status':'PASS','utc':utc(),'verified_installed_awesun_accepted':True,
        'verified_agent_path_accepted':True,
        'negative_cases':cases+['pure C','name-only AweSun','unresolved Python'],'new_model_forwards':0,'new_updates':0})
    print('AWESUN GUARD POLICY SELFTEST PASS; compute/unverified processes still blocked',flush=True)

if __name__=='__main__':main()
