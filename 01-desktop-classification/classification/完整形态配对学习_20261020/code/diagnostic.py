"""Fixed synthetic representation diagnostic after all final weights lock; no selection."""
from study import *
from shape_pairs import make_pair,pair_descriptors,contrastive_loss

def run_diagnostic(finals,binding):
    lock=read(ROOT/'results/all_finals_lock.json')
    assert digest(lock['payload'])==lock['payload_sha256'] and lock['payload']['finals']==finals
    manifest=read(ROOT/'data/diagnostic_manifest.json')['records'];assert len(manifest)==64
    directory=ROOT/'results/synthetic_diagnostic';directory.mkdir(exist_ok=True)
    controls=[dict(r['final'],arm=CONTROL,fold=r['fold'],seed=r['seed']) for r in read(ROOT/'data/control_references.json')['runs']]
    rows=[];files=[]
    for final in controls+finals:
        path=directory/f"{final['arm']}_fold{final['fold']}_seed{final['seed']}.json"
        if path.exists():
            tx=read(path);v=tx['payload'];assert digest(v)==tx['payload_sha256']
            assert v['final_sha256']==final['sha256'] and v['binding_sha256']==binding
            for f in v['files']:verify(f)
            rows+=v['records'];files += v['files']+[entry(path)];continue
        verify(final);model=base.new_model(torch.device('cuda'));saved=torch.load(final['path'],map_location='cpu',weights_only=False)
        if final['arm']==CONTROL:
            assert saved['source_sha256']==base.SOURCE_SHA and saved['completed_optimizer_steps']==600
            model.load_state_dict(saved['model'],strict=True);assert base.model_state_hash(model)==saved['model_state_sha256']
        else:
            assert saved['binding_sha256']==binding and saved['protocol']==cfg() and saved['completed_optimizer_steps']==600
            strict_reconstruct(model,saved)
        model.eval();before=base.model_state_hash(model);modelrows=[];descriptors=[]
        with torch.inference_mode():
            for item in manifest:
                pair=make_pair(item['seed'],item['step'],'diagnostic')
                assert all(pair[k]==item[k] for k in ('image_sha256','grid_sha256','metadata_sha256'))
                d,r=pair_descriptors(model,pair,torch.device('cuda'));loss,metrics=contrastive_loss(d,r)
                assert torch.allclose(r,d.reshape(4,64,16).flip(-1).reshape(4,-1),atol=2e-7,rtol=0)
                descriptors.append(d.numpy())
                modelrows.append(dict(arm=final['arm'],fold=final['fold'],seed=final['seed'],diagnostic_step=item['step'],
                    families=pair['metadata']['families'],final_sha256=final['sha256'],**metrics))
        assert before==base.model_state_hash(model)
        npz=save_npz(path.with_suffix('.npz'),descriptors=np.stack(descriptors),
            binding_sha256=binding,final_sha256=final['sha256'],manifest_sha256=sha(ROOT/'data/diagnostic_manifest.json'))
        commit(path,dict(binding_sha256=binding,final_sha256=final['sha256'],records=modelrows,files=[npz],
            model_state_before=before,model_state_after=base.model_state_hash(model),model_unchanged=True,optimizer_calls=0))
        rows+=modelrows;files += [npz,entry(path)];del model,saved;torch.cuda.empty_cache()
        status('fixed_synthetic_representation_diagnostic',completed_models=len(files)//2,total_models=18,binding_sha256=binding)
    assert len(rows)==18*64
    csvfile(ROOT/'results/synthetic_diagnostic.csv',rows);files.append(entry(ROOT/'results/synthetic_diagnostic.csv'))
    summaries=[]
    for arm in (CONTROL,ARM):
        for seed in SEEDS:
            rr=[r for r in rows if r['arm']==arm and r['seed']==seed];assert len(rr)==3*64
            summaries.append(dict(arm=arm,seed=seed,dependent_fold_group_presentations=len(rr),
                loss=float(np.mean([r['shape_pair_loss'] for r in rr])),retrieval=float(np.mean([r['shape_pair_retrieval'] for r in rr])),
                positive_similarity=float(np.mean([r['shape_positive_similarity'] for r in rr])),other_similarity=float(np.mean([r['shape_other_similarity'] for r in rr]))))
    immutable(ROOT/'results/synthetic_diagnostic.json',dict(records=rows,summary=summaries,
        scope='Fixed64procedural path groups repeated across folds/seeds. Instance retrieval, not aurora F1, independent physical shape validation, or selection.',
        training_updates=0,all9finals_locked_before=True,files=files,binding_sha256=binding))

