"""Read safetensors headers and current protocol only. Never loads a model or GPU."""
from pathlib import Path
import json,struct,hashlib,re,math,collections
ROOT=Path(__file__).resolve().parent
CURRENT=Path('D:/classification/MD知识单组B1200步实验_20261026')
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=read(CURRENT/'protocol.json');model=Path(p['model_path'])
index=read(model/'model.safetensors.index.json');tensors={}
for file in sorted(set(index['weight_map'].values())):
    with (model/file).open('rb') as f:
        size=struct.unpack('<Q',f.read(8))[0];assert size<16*2**20
        header=json.loads(f.read(size))
    tensors.update({k:v for k,v in header.items() if k!='__metadata__'})
merger_re=re.compile(r'model\.visual\.(?:merger|deepstack_merger_list\.[0-2])\.linear_fc[12]\.weight')
language_re=re.compile(r'model\.language_model\.layers\.\d+\.self_attn\.(?:q_proj|v_proj)\.weight')
language=[];mergers=[]
for name,t in sorted(tensors.items()):
    target=None
    if language_re.fullmatch(name):target=language
    elif merger_re.fullmatch(name):target=mergers
    if target is not None:
        assert len(t['shape'])==2
        target.append({'module':name.removesuffix('.weight'),'shape':t['shape'],'base_dtype':t['dtype'],
            'rank8_LoRA_parameters':8*sum(t['shape'])})
assert len(language)==72 and len(mergers)==8
language_count=sum(r['rank8_LoRA_parameters'] for r in language)
merger_count=sum(r['rank8_LoRA_parameters'] for r in mergers)
assert language_count==2949120 and merger_count==475136
whole_merger_params=sum(math.prod(t['shape']) for name,t in tensors.items() if re.match(r'model\.visual\.(?:merger\.|deepstack_merger_list\.[0-2]\.)',name))
train=read(CURRENT/'data/train.json')['records'];dev=read(CURRENT/'data/development_labels.json')['records']
report={'state':'CPU_HEADER_AND_POLICY_PASS_ONLY','time_scope':'No GPU allocation, forward, generation or optimizer step',
    'current_root':str(CURRENT),'current_binding_sha256':sha(CURRENT/'binding.json'),
    'current_protocol_sha256':sha(CURRENT/'protocol.json'),'knowledge_sha256':p['knowledge_sha256'],
    'language_targets':language,'proposed_merger_targets':mergers,
    'existing_language_parameters':language_count,'additional_merger_parameters':merger_count,
    'proposed_total_trainable_parameters':language_count+merger_count,
    'proposed_total_target_modules':80,'proposed_total_trainable_tensors':160,
    'full_merger_parameters':whole_merger_params,
    'additional_FP32_parameter_gradient_Adam_states_MiB':merger_count*16/2**20,
    'FP32_full_merger_parameter_gradient_Adam_states_MiB':whole_merger_params*16/2**20,
    'memory_estimate_excludes_activations_quantization_temporaries_optimizer_overhead':True,
    'GPU_memory_or_improvement_not_yet_tested':True,
    'vision_backbone_remains_frozen':True,'current_DeepStack_already_present':True,
    'source_images':len(train)+len(dev),'training_images':len(train),'development_images':len(dev),
    'source_resolution_histogram':dict(collections.Counter(f"{r['width']}x{r['height']}" for r in train+dev)),
    'automatic_correctness_scoring':False,'new_real_updates':0,'new_synthetic_updates':0,'new_generations':0}
(ROOT/'adapter_target_inventory.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
candidate={'state':'DESIGN_ONLY_NOT_FROZEN_NOT_LAUNCHED','purpose':'Test domain adaptation of existing vision-language mergers, inspired by Qwen3-VL sections2.2/3.1; not a reproduced paper ablation',
    'run_after_current_B':'No automatic queue or launch created',
    'candidate':'B_MD_plus_merger_LoRA','baseline':str(CURRENT),
    'keep_same':['base model/revision','275 train and46 used development images','MD prompt per input','batch4/micro1','seed26','answer-only coordinate CE','image order','1200 fixed final endpoint','no automatic F1/correctness scoring'],
    'single_changed_factor':'Add rank8 alpha16 dropout0 LoRA to the8 main/DeepStack merger linear projections; keep72 language q/v targets',
    'target_regex':r'model\.(?:language_model\.layers\.\d+\.self_attn\.(q_proj|v_proj)|visual\.(?:merger|deepstack_merger_list\.[0-2])\.linear_fc[12])',
    'expected_modules':80,'expected_adapter_tensors':160,'expected_adapter_elements':language_count+merger_count,
    'initialization':'Copy original B language adapters exactly; initialize added merger LoRA with zero B matrices and a separately recorded seed; restore original training RNG before first real batch. Confirm same initial function within recorded numeric tolerance.',
    'preflight_must_not_reuse_B_GPU_proof':'The target set and backward graph changed: need a separate measured GPU preflight, finite loss/gradient checks, all4 merger paths receive gradients, unchanged frozen backbone hash, complete160 tensor restore and one next-step replay fixture.',
    'reuse_144_key_checks_forbidden':True,'automatic_resume':False,'human_review':'Paired randomized model identity on same images, include empty predictions and preservation of previously acceptable regions; same46 remains development, not a fresh blind test.',
    'secondary_crop_verifier':'Separate future task. Requires human verified positive/negative/uncertain candidate crops and context; unannotated is not negative; do not mix this change into the first adapter ablation.',
    'performance_claim':'Hypothesis only. No evidence yet that this improves aurora localization or knowledge use.'}
(ROOT/'candidate_protocol.json').write_text(json.dumps(candidate,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in report.items() if k not in ['language_targets','proposed_merger_targets']},ensure_ascii=True))
