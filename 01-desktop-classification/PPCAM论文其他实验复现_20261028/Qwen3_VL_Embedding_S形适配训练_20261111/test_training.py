"""CPU fixture checks only; no real-model forward or scientific training result."""
import contextlib, importlib.util, io, json, tempfile
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('adapter_app',ROOT/'app.py')
app=importlib.util.module_from_spec(spec);spec.loader.exec_module(app)

def test():
    c=app.load_config(ROOT/'config.json');c.update(epochs=3,batch_size=4,rank=4,learning_rate=.002)
    torch.manual_seed(26);m=app.make_adapter(c)
    x=torch.nn.functional.normalize(torch.randn(8,2048),dim=-1)
    t=torch.nn.functional.normalize(torch.randn(12,2048),dim=-1)
    logits,anchor=m(x,t,4)
    expected=(x@t.T).reshape(8,3,4).mean(-1)/c['temperature']
    assert torch.allclose(logits,expected,atol=1e-6), 'Residual must start as identity'
    assert abs(float(anchor))<1e-5
    optimizer=torch.optim.AdamW(m.parameters(),lr=.003)
    yy=torch.tensor([0,1,2,0,1,2,0,1]);before=float(torch.nn.functional.cross_entropy(logits,yy))
    for _ in range(12):
        optimizer.zero_grad();logits,anchor=m(x,t,4)
        loss=torch.nn.functional.cross_entropy(logits,yy)+c['anchor_weight']*anchor
        loss.backward();optimizer.step()
    after=float(torch.nn.functional.cross_entropy(m(x,t,4)[0],yy))
    assert after<before, (before,after)
    assert m.image.up.weight.grad.abs().sum()>0 and m.text.up.weight.grad.abs().sum()>0
    assert app.crop_box([1.2,2.3,12.4,14.2],[20,30],1.1)==(0,1,13,15)
    # Resume must reproduce uninterrupted model and scheduler exactly.
    rows=[dict(id=f'{split}_{i}',image='fixture.png',image_sha256='fixture',box=[0,0,16,16],
        size=[16,16],split=split,label=i%3) for split,count in [('train',12),('validation',6),('test',6)] for i in range(count)]
    bank=app.read(ROOT/'text_bank.json')
    selected=[r for r in rows if r['split']!='test']
    rng=np.random.default_rng(99);features=rng.normal(size=(len(selected),2048)).astype('float32')
    features/=np.linalg.norm(features,axis=1,keepdims=True)
    tv=rng.normal(size=(12,2048)).astype('float32');tv/=np.linalg.norm(tv,axis=1,keepdims=True)
    hv=tv.reshape(3,4,2048)[:,:2].reshape(6,2048)
    class Fake:
        started=0;completed=0;hits=0
        def encode(self,entries,kind,tag):
            if tag=='ROI_TRAIN_VALIDATION':
                assert len(entries)==18,'Test split must not be encoded';return features
            return tv if tag=='MAIN_TEXT' else hv
        def release(self):pass
    temp=ROOT/'test_artifacts';temp.mkdir(exist_ok=True)
    directory=Path(tempfile.mkdtemp(prefix='cpu_',dir=temp))
    full=directory/'full';partial=directory/'resume';full.mkdir();partial.mkdir()
    # CPU only even when machine has CUDA; no model encoder is instantiated.
    original_cuda=torch.cuda.is_available;torch.cuda.is_available=lambda:False
    original_log=app.log
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            app.STOP=False;assert app.training(c,bank,rows,full,Fake())
            def stop_after_batch(run,stage,**fields):
                original_log(run,stage,**fields)
                if stage=='TRAIN' and fields['updates']=='2/9':app.STOP=True
            app.log=stop_after_batch
            assert not app.training(c,bank,rows,partial,Fake())
            state=torch.load(partial/'last.pt',weights_only=False)
            assert state['step']==2 and state['cursor']==2
            app.log=original_log;app.STOP=False
            assert app.training(c,bank,rows,partial,Fake(),resume=True)
        a=torch.load(full/'final.pt',weights_only=False);b=torch.load(partial/'final.pt',weights_only=False)
        assert a['step']==b['step']==9
        assert all(torch.equal(a['model'][k],b['model'][k]) for k in a['model']), 'Resume repeated/lost updates'
        assert a['scheduler']==b['scheduler']
    finally:
        torch.cuda.is_available=original_cuda;app.log=original_log;app.STOP=False
    receipt=dict(status='PASS',fixture_only=True,real_encoder_forwards=0,formal_training_updates=0,
        checks=['identity_initialization','image_and_text_gradients','fixture_loss_decrease',
        'coordinate_crop','test_not_encoded','pause_checkpoint_cursor','resume_bitwise_equal','resume_scheduler_equal'],
        loss_before=before,loss_after=after,fixture_artifacts=str(directory))
    app.write(ROOT/'checks/cpu_selftest.json',receipt)
    print(json.dumps(receipt,ensure_ascii=False))

if __name__=='__main__':test()
