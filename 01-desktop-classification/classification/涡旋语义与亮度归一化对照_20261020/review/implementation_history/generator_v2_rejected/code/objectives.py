"""Old paired update plus optional category-specific synthetic detection loss."""
from study import *
from photometry import transform

SEMANTIC_WEIGHT=.25
def update(model,optimizer,real,aux,semantic,device,arm,real_micro=2,aux_micro=2,semantic_micro=2,step_optimizer=True):
    real=dict(real,image=transform(real['image'],is_lcn(arm)))
    aux=dict(aux,image=transform(aux['image'],is_lcn(arm)))
    result=detector.backward_objective(model,optimizer,real,aux,device,448,real_micro,aux_micro)
    result['semantic_detection_loss']=0.
    if is_semantic(arm):
        assert semantic is not None
        batch=dict(semantic,image=transform(semantic['image'],is_lcn(arm)))
        normalizers=detector.normalizers(batch,224)
        for start in range(0,len(batch['boxes']),semantic_micro):
            end=start+semantic_micro
            part=dict(image=batch['image'][start:end].to(device),boxes=batch['boxes'][start:end],loss_normalizers=normalizers)
            loss,_=detector.detection_loss(model(part['image']),part,224)
            (SEMANTIC_WEIGHT*loss).backward()
            result['semantic_detection_loss']+=float(loss.detach())
        result['loss']+=SEMANTIC_WEIGHT*result['semantic_detection_loss']
    assert all(p.grad is None for p in model.encoder.parameters())
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    assert all(np.isfinite(v) for v in result.values())
    if step_optimizer:optimizer.step()
    return dict(result,semantic_weight=SEMANTIC_WEIGHT if is_semantic(arm) else 0.)
