"""Final local source/state check after numerical GPU preflight; no optimizer."""
from pathlib import Path
import ast
import copy
import os
import sys
import torch
from common import *
import train_resolution as runner


def main():
    preflight=read(ROOT/'review/preflight.json')
    assert preflight['status']=='PASS' and preflight['synthetic_only_optimizer_calls']==7
    for x in preflight['code_and_protocol']:verify_entry(x)
    assert preflight['formal_protocol']['sha256']==sha(ROOT/'protocol.json')
    code=[p for p in (ROOT/'code').glob('*.py')]+[ROOT/'snapshots/reference_replay.py']
    for p in code:ast.parse(p.read_text('utf-8'),filename=str(p))
    # Signed index and interrupted cache behavior, on isolated owned mock data.
    area=ROOT/'review/source_gate_artifacts';area.mkdir(parents=True,exist_ok=True)
    cp=area/'checkpoints';cp.mkdir(exist_ok=True)
    ix=engine.verify_checkpoint_index(cp)
    if not ix['checkpoints']:
        engine.save_checkpoint_once(cp,dict(completed_optimizer_steps=100,model=dict(test=torch.tensor([1.,2.])),formal_training=False),ix)
    engine.verify_checkpoint_index(cp)
    saved=torch.load(cp/ix['checkpoints'][0]['file'],map_location='cpu',weights_only=False)
    assert saved['model']['test'].tolist()==[1.,2.]
    valid_npz=area/'cache.npz'
    first=runner.save_npz(valid_npz,array=np.arange(8),binding_sha256='SYNTHETIC_MOCK')
    second=runner.save_npz(valid_npz,array=np.arange(8),binding_sha256='SYNTHETIC_MOCK')
    assert first==second
    try:runner.save_npz(valid_npz,array=np.arange(9),binding_sha256='DIFFERENT')
    except AssertionError:pass
    else:raise AssertionError('Mismatched uncommitted cache was accepted')
    assert sha(valid_npz)==first['sha256']
    mock=area/'immutable.json';runner.immutable_json(mock,dict(x='original'))
    try:runner.immutable_json(mock,dict(x='different'))
    except AssertionError:pass
    else:raise AssertionError('Unknown JSON was overwritten')
    assert read(mock)==dict(x='original')
    # Match implementation must prefer cardinality over one larger overlap.
    source_rows=[]
    for c in read(ROOT/'data/control_references.json')['runs']:
        assert c['final']['completed_optimizer_steps']==600
        for h in c['paired_history']:
            rr=engine.batch_records([r for r in records() if r['fold']!=c['fold']],c['seed'],h['step'],4)
            assert [r['id'] for r in rr]==h['sample_ids']
        verify_entry(c['final']);verify_entry(c['final_lock']);verify_entry(c['resume_index'])
    source=read(REPLAY/'results/oof_records.json')['records']
    for row in source:
        if row['arm']=='geometry_replay':
            mm=engine.match_one_to_one(row['predictions_native'],row['ground_truth_boxes_native'],.5)
            assert (mm['tp'],mm['fp'],mm['fn'])==(row['tp'],row['fp'],row['fn'])
            source_rows.append(row)
    assert len(source_rows)==117
    assert sum(len(c['paired_history']) for c in read(ROOT/'data/control_references.json')['runs'])==5400
    result=dict(status='PASS_LOCAL_SOURCE_AND_STATE_CHECK',created_utc=utc_now(),reviewer='same author local check, not independent P1',
        source_files=[entry(p) for p in sorted(code)],gpu_preflight=entry(ROOT/'review/preflight.json'),
        tested_224_model_loss_update_components_unchanged=True,checkpoint_signed_index_roundtrip=True,
        exact_uncommitted_npz_only_reuse=True,different_uncommitted_npz_rejected_and_preserved=True,
        unknown_json_not_overwritten=True,paired_sample_lists_checked=5400,control_oof_rows_recomputed=117,
        frozen_writer_outputs='All new model/checkpoint/log/evaluation paths derive from the new ROOT; prior roots only read as bound dependencies.',
        new_optimizer_updates=0)
    atomic_json(ROOT/'review/source_gate.json',result)
    print('PASS final local source/state gate; no optimizer calls;117control rows/5400paired histories checked.')


if __name__=='__main__':main()
