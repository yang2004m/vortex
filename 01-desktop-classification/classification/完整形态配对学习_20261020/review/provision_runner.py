"""Create the new, not-yet-frozen runner from the already audited stage1 transaction code."""
from pathlib import Path
ROOT=Path(__file__).absolute().parent.parent
src=ROOT.parent/'真实形态泛化增强_20261019'/'code'
text=(src/'run_study.py').read_text(encoding='utf-8')
replacements=[
('Nine fixed augmentation runs.', 'Nine fixed shape-pair runs.'),
('from augmentation import batch as augmented_batch','from shape_pairs import make_pair,update'),
("real=augmented_batch(rr,p);aux=base.cache_batch(seed,step,aux_index)","real=base.make_batch(rr,448);aux=base.cache_batch(seed,step,aux_index)\n            pair=make_pair(seed,step)\n            assert all(pair[k]==p['pair'][k] for k in ('image_sha256','grid_sha256','metadata_sha256'))"),
("metrics=detector.update(model,optimizer,real,aux,torch.device('cuda'),size=448)","metrics=update(model,optimizer,real,aux,pair,torch.device('cuda'))"),
("assert h['augmentation_parameter_sha256']==digest(p['augmentation_parameters'])", "assert h['pair_image_sha256']==p['pair']['image_sha256'] and h['pair_grid_sha256']==p['pair']['grid_sha256'] and h['pair_metadata_sha256']==p['pair']['metadata_sha256']"),
("augmentation_parameter_sha256=digest(p['augmentation_parameters']),actual_augmented_image_tensor_sha256=imagehash,**metrics", "pair_image_sha256=pair['image_sha256'],pair_grid_sha256=pair['grid_sha256'],pair_metadata_sha256=pair['metadata_sha256'],actual_real_image_tensor_sha256=imagehash,**metrics"),
("model.load_state_dict(saved['model'],strict=True);assert base.model_state_hash(model)==saved['model_state_sha256']", "strict_reconstruct(model,saved);assert base.model_state_hash(model)==saved['model_state_sha256']"),
("model.load_state_dict(final['model'],strict=True);assert base.model_state_hash(model)==final['model_state_sha256']", "strict_reconstruct(model,final);assert base.model_state_hash(model)==final['model_state_sha256']"),
("model=model.state_dict(),optimizer=optimizer.state_dict()", "model=delta_state(model),checkpoint_format='exact_nonencoder_delta_v1',optimizer=optimizer.state_dict()"),
("source_weights_and_all_large_checkpoints", "source_weights_and_all_checkpoints"),
("augmentation_is_only_changed_training_factor=True", "shape_pair_is_only_added_training_objective=True")]
for old,new in replacements:
    if old=='source_weights_and_all_large_checkpoints':continue
    assert old in text,old
    text=text.replace(old,new)
text=text.replace("assert saved['seed']==seed", "assert saved['checkpoint_format']=='exact_nonencoder_delta_v1'\n        assert saved['seed']==seed")
target=ROOT/'code/run_study.py';assert not target.exists();target.write_text(text,encoding='utf-8')
target=ROOT/'code/supervise.py';assert not target.exists();target.write_bytes((src/'supervise.py').read_bytes())
print('Created a separate stage2 runner and supervisor, not launched.')
