import argparse,sys,time
from pathlib import Path
from fast_common import read,write,ROOT,verify,original
from fast_online import FastOnline
import train_worker as training
import torch
def main(a):
    verify();c=read(a.job);execution=read(a.execution)[c['id']]
    c={**c,'micro_batch':execution['micro'],'gradient_checkpointing':execution['checkpoint'],'vision_micro_batch':2,'cache_device':'cuda'}
    training.Online=FastOnline;normal_write=training.write
    def with_telemetry(path,value):
        if Path(path).name=='live.json':value={**value,'execution':execution,'cuda_allocated_gib':torch.cuda.memory_allocated()/1024**3,'cuda_reserved_gib':torch.cuda.memory_reserved()/1024**3,'accelerated':True}
        normal_write(path,value)
    training.write=with_telemetry
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    training.train(c,a.out,a.run)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);p.add_argument('--execution',required=True);p.add_argument('--out',required=True);p.add_argument('--run',required=True);main(p.parse_args())
