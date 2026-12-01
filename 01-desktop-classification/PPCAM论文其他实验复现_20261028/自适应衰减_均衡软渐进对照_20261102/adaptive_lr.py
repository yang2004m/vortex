"""Validation-loss plateau control; separate EMA and scheduler state are checkpointed."""
import math

def json_lr_state(state):
    """Encode only known scheduler sentinels; unexpected nonfinite training values still fail."""
    import copy
    value=copy.deepcopy(state)
    scheduler=value.get('scheduler')
    if scheduler is not None:
        for key in ['mode_worse','best']:
            v=scheduler.get(key)
            if isinstance(v,float) and math.isinf(v):scheduler[key]={'scheduler_sentinel':'+inf' if v>0 else '-inf'}
    return value

class LRControl:
    def __init__(self,optimizer,mode,c):
        from torch.optim.lr_scheduler import ReduceLROnPlateau
        if mode not in ['fixed','plateau']:raise ValueError(mode)
        self.mode=mode;self.ema=None;self.validation_checks=0;self.c=c['plateau'];self.optimizer=optimizer
        self.scheduler=ReduceLROnPlateau(optimizer,mode='min',factor=self.c['factor'],patience=self.c['patience'],
            threshold=self.c['threshold'],threshold_mode=self.c['threshold_mode'],cooldown=self.c['cooldown'],min_lr=self.c['min_lr']) if mode=='plateau' else None

    def step(self,value):
        if not math.isfinite(value):raise ValueError('Nonfinite validation loss; no LR decision')
        self.validation_checks+=1
        self.ema=value if self.ema is None else self.c['ema_alpha']*value+(1-self.c['ema_alpha'])*self.ema
        before=float(self.optimizer.param_groups[0]['lr'])
        if self.scheduler is not None:self.scheduler.step(self.ema)
        after=float(self.optimizer.param_groups[0]['lr'])
        assert 0<after<=before
        return {'validation_loss_ema':self.ema,'learning_rate_next':after,'lr_reduced':after<before,
                'bad_validation_checks':0 if self.scheduler is None else self.scheduler.num_bad_epochs}

    def state_dict(self):
        return {'mode':self.mode,'ema':self.ema,'validation_checks':self.validation_checks,
                'scheduler':None if self.scheduler is None else self.scheduler.state_dict()}

    def load_state_dict(self,state):
        assert state['mode']==self.mode
        self.ema=state['ema'];self.validation_checks=state['validation_checks']
        if self.scheduler is not None:self.scheduler.load_state_dict(state['scheduler'])

    def json_state_dict(self):
        return json_lr_state(self.state_dict())

def aggregate_validation_loss(batch_losses):
    # The frozen V1 loss is normalized by max(1, positive-image count) in each batch.
    # Reassemble its numerator before dividing by the full validation positive count.
    denominator=sum(npos for loss,npos in batch_losses)
    if not denominator:raise ValueError('This validation set must contain positive references')
    return sum(loss*max(1,npos) for loss,npos in batch_losses)/denominator
