"""One image plus three texts; zero optimizer updates. Never launches training."""
import datetime
from pathlib import Path
import numpy as np
import app

def main():
    c=app.load_config(app.ROOT/'config.json');app.setup(c)
    bank=app.read(app.ROOT/'text_bank.json');rows=app.manifest(c,bank)
    row=next(r for r in rows if r['split']=='train' and r['label']==0)
    run=app.ROOT/'checks'/('encoder_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    run.mkdir(parents=True)
    lock=app.acquire(run)
    enc=None
    try:
        context=app.cache_context(c);enc=app.CachedEncoder(c,run,context)
        image_entries=app.region_entries([row],c)
        texts=[dict(key=g['main'][0],load=lambda g=g:g['main'][0]) for g in bank['groups']]
        v=enc.encode(image_entries,'image','SMOKE_ONE_REGION')
        t=enc.encode(texts,'text','SMOKE_THREE_TEXTS')
        before=enc.started
        v2=enc.encode(image_entries,'image','CACHE_REPEAT')
        t2=enc.encode(texts,'text','CACHE_REPEAT')
        assert np.array_equal(v,v2) and np.array_equal(t,t2) and enc.started==before
        app.write(run/'receipt.json',dict(status='PASS',image_shape=list(v.shape),text_shape=list(t.shape),
            new_encoder_started=enc.started,new_encoder_completed=enc.completed,repeat_new_forwards=0,
            optimizer_updates=0,cache_repeat_bitwise_equal=True,context=context,
            image_id=row['id'],scores=(v@t.T).tolist(),note='Engineering smoke only; not a semantic evaluation.'))
        app.log(run,'SMOKE_PASS',new_forwards=enc.completed,optimizer_updates=0,repeat_forwards=0)
    except Exception as e:
        import traceback
        app.write(run/'failure.json',dict(error=str(e),traceback=traceback.format_exc(),optimizer_updates=0))
        raise
    finally:
        if enc is not None:enc.release()
        lock.unlink()

if __name__=='__main__':main()
