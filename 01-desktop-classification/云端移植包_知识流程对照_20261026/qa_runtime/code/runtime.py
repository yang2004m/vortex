from shared import *
import copy, random, sys

P = read(ROOT/'protocol.json')
sys.path.insert(0, P['dependency_root'])
os.environ.update(HF_HOME=str(ROOT/'cache/hf'), TORCH_HOME=str(ROOT/'cache/torch'),
    XDG_CACHE_HOME=str(ROOT/'cache'), TEMP=str(ROOT/'tmp'), TMP=str(ROOT/'tmp'),
    HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_XET='1',
    TOKENIZERS_PARALLELISM='false', CUBLAS_WORKSPACE_CONFIG=':4096:8', PYTHONDONTWRITEBYTECODE='1')
import numpy as np
import torch
from PIL import Image, ImageDraw

KNOWLEDGE = (ROOT/'data/source/knowledge.md').read_bytes().decode('utf-8-sig')
assert sha(ROOT/'data/source/knowledge.md') == P['knowledge_sha256']
COMMON = ('【领域参考资料原文】\n' + KNOWLEDGE + '\n【共同观察方法】\n' + P['shared_template']
          + '\n【位置判据解释】\n' + P['position_interpretation']
          + '\n只依据当前图片的可见形态。描述像卷绕的外观，不从单帧断言真实旋转、速度或磁场。')
GLOBAL_TASK = ('\n【本次任务】定位图中所有涡旋极光的局部区域。只输出JSON数组，格式[[x1,y1,x2,y2],...]，'
               '坐标归一化到0至1000；没有目标时输出[]。不要框住整条极光带，不要添加说明文字。')
REGION_TASK = ('\n【本次任务】第一张是完整图像，第二张是同一候选区域扩大1.5倍的局部视图。'
              '青色细框指示待判断区域，细框本身不是图像证据。结合全图上下文判断框内是否为涡旋极光。'
              '只输出JSON对象{"decision":"target"}或{"decision":"non_target"}。')
AUX_REQUEST = ('请说明你对同一图片/区域的观察步骤或主要依据。仅描述可见内容，允许不确定；'
               '不要求标准S形或闭环，端部位置不一票否决。')


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all()}


def rng_restore(state):
    random.setstate(state['python']); np.random.set_state(state['numpy']); torch.set_rng_state(state['torch'])
    torch.cuda.set_rng_state_all(state['cuda'])


def tensor_sha(tensor):
    tensor = tensor.detach().cpu().contiguous()
    h = hashlib.sha256()
    h.update(str(tensor.dtype).encode()); h.update(str(tuple(tensor.shape)).encode())
    h.update(tensor.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def state_sha(state):
    h = hashlib.sha256()
    for name in sorted(state):
        h.update(name.encode()); h.update(tensor_sha(state[name]).encode())
    return h.hexdigest()


def equal_tree(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a.cpu(), b.cpu())
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and np.array_equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and set(a) == set(b) and all(equal_tree(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return type(a) == type(b) and len(a) == len(b) and all(equal_tree(x, y) for x, y in zip(a, b))
    return a == b


def adapter_state(model):
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


def load_adapter(model, state):
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    assert set(params) == set(state) and len(params) == 144
    with torch.no_grad():
        for n, p in params.items():
            assert p.shape == state[n].shape and p.dtype == state[n].dtype
            p.copy_(state[n].to(p.device))
    assert state_sha(adapter_state(model)) == state_sha(state)


def frozen_value_sha(model):
    allowed = set(read(ROOT/'data/runtime_bias_contract.json')['allowed_exact_dtype_transition_keys'])
    state = model.state_dict()
    assert allowed.issubset(state)
    h = hashlib.sha256()
    for name in sorted(state):
        if '.lora_' in name:
            continue
        value = state[name]
        h.update(name.encode())
        if name in allowed:
            assert value.dtype in [torch.float16, torch.float32]
            cpu = value.detach().cpu()
            assert torch.equal(cpu.float(), cpu.half().float()), name
            h.update(tensor_sha(cpu.half()).encode())
        else:
            h.update(tensor_sha(value).encode())
    return h.hexdigest()


def processor():
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(P['model_path'], min_pixels=P['input']['min_pixels'],
        max_pixels=P['input']['max_pixels'], local_files_only=True, trust_remote_code=False)
    proc.image_processor.min_pixels = P['input']['min_pixels']
    proc.image_processor.max_pixels = P['input']['max_pixels']
    proc.image_processor.size = {'shortest_edge': P['input']['min_pixels'], 'longest_edge': P['input']['max_pixels']}
    return proc


def load_model():
    from transformers import Qwen3VLForConditionalGeneration, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.enable_flash_sdp(False); torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    seed_all(P['training']['seed'])
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                              bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(P['model_path'], quantization_config=quant,
        torch_dtype=torch.float16, device_map={'':'cuda:0'}, attn_implementation='sdpa',
        local_files_only=True, trust_remote_code=False)
    model.requires_grad_(False)
    seed_all(P['training']['seed'])
    model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0., bias='none',
        task_type='CAUSAL_LM', target_modules=P['adapter']['target_regex']))
    params = [(n,p) for n,p in model.named_parameters() if p.requires_grad]
    assert len(params) == 144 and all('.language_model.' in n and '.lora_' in n for n,p in params)
    for n,p in params:
        p.data = p.data.float()
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    training_mode(model)
    return model, processor(), {'trainable_elements': sum(p.numel() for n,p in params),
        'trainable_names': [n for n,p in params], 'adapter_tensors':len(params), 'model_bytes':model.get_memory_footprint()}


def training_mode(model):
    model.train(); model.get_base_model().model.visual.eval()


def input_images(task, records):
    if task['kind'] == 'region':
        images = []
        for v in task['views']:
            assert sha(ROOT/v['path']) == v['sha256']
            with Image.open(ROOT/v['path']) as image:
                images.append(image.convert('RGB'))
        return images
    record = records[task['image_id']]
    assert sha(ROOT/record['path']) == record['sha256']
    with Image.open(ROOT/record['path']) as image:
        return [image.convert('RGB')]


def prepare_images(proc, images, kind, primary=None, auxiliary=''):
    prompt = COMMON + (REGION_TASK if kind == 'region' else GLOBAL_TASK)
    assert prompt.count(KNOWLEDGE) == 1
    messages = [{'role':'user', 'content':[{'type':'image'} for _ in images] + [{'type':'text','text':prompt}]}]
    prefix = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prefix_ids = proc(text=[prefix], images=images, return_tensors='pt')
    spans = []
    if primary is None:
        assert not auxiliary
        inputs = prefix_ids
        main_end = prefix_ids['input_ids'].shape[1]
    else:
        messages.append({'role':'assistant','content':primary})
        first = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        first_inputs = proc(text=[first], images=images, return_tensors='pt')
        main_end = first_inputs['input_ids'].shape[1]
        spans.append({'kind':'primary','start':prefix_ids['input_ids'].shape[1], 'end':main_end, 'weight':1.})
        inputs = first_inputs
        if auxiliary:
            messages.append({'role':'user','content':AUX_REQUEST})
            aux_prefix = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            aux_ids = proc(text=[aux_prefix], images=images, return_tensors='pt')
            messages.append({'role':'assistant','content':auxiliary})
            full = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            inputs = proc(text=[full], images=images, return_tensors='pt')
            spans.append({'kind':'auxiliary','start':aux_ids['input_ids'].shape[1],
                          'end':inputs['input_ids'].shape[1], 'weight':.2})
        assert torch.equal(inputs['input_ids'][:,:main_end], first_inputs['input_ids'])
        assert torch.equal(inputs['input_ids'][:,:prefix_ids['input_ids'].shape[1]], prefix_ids['input_ids'])
        assert all(s['end'] > s['start'] > 0 for s in spans)
    length = inputs['input_ids'].shape[1]
    assert length <= P['training']['max_sequence_tokens'], ('No silent truncation',length)
    grid = inputs['image_grid_thw'].tolist()
    assert grid == [[1,28,28] for _ in images], grid
    return {'inputs':inputs, 'spans':spans,
            'metadata': {'input_sha256':state_sha(inputs), 'input_tokens':length,
                         'prefix_tokens':prefix_ids['input_ids'].shape[1], 'main_end':main_end,
                         'main_prefix_sha256':tensor_sha(inputs['input_ids'][:,:main_end]),
                         'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),
                         'knowledge_sha256':P['knowledge_sha256'], 'knowledge_included_once':True,
                         'grid':grid, 'spans':spans, 'primary_target':primary,
                         'auxiliary_present':bool(auxiliary)}}


def prepare_task(proc, task, records, arm, supervised=True):
    e = prepare_images(proc, input_images(task, records), task['kind'],
                       task['primary_target'] if supervised else None,
                       task['aux_by_arm'][arm] if supervised else '')
    e['task_id'] = task['task_id']
    return e


def optimizer(model):
    return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=P['training']['lr'],
        betas=tuple(P['training']['betas']), weight_decay=P['training']['weight_decay'])


def scaler():
    return torch.amp.GradScaler('cuda', init_scale=P['training']['AMP']['initial_scale'], growth_interval=2000)


def span_losses(model, example):
    inputs = {k:v.to('cuda:0') for k,v in example['inputs'].items()}
    start = min(s['start'] for s in example['spans'])
    keep = inputs['input_ids'].shape[1] - start + 1
    with torch.autocast('cuda', dtype=torch.float16):
        out = model(**inputs, use_cache=False, logits_to_keep=keep, return_dict=True)
        assert out.logits.shape[1] == keep
        offset = start - 1
        values = {}
        total = None
        for segment in example['spans']:
            begin, end = segment['start'], segment['end']
            logits = out.logits[:,begin-1-offset:end-1-offset,:]
            target = inputs['input_ids'][:,begin:end]
            value = torch.nn.functional.cross_entropy(logits.float().reshape(-1,logits.shape[-1]), target.reshape(-1))
            assert torch.isfinite(value), segment['kind']
            values[segment['kind']] = float(value.detach())
            term = value * segment['weight']
            total = term if total is None else total + term
    return total, values


def update(model, opt, scale, examples, context):
    assert len(examples) == 4
    before_rng = rng_state()
    before_steps = [int(v['step']) for v in opt.state_dict()['state'].values()]
    attempts = 0
    while True:
        attempts += 1
        rng_restore(before_rng); training_mode(model); opt.zero_grad(set_to_none=True)
        event('amp_attempt_start', **context, amp_attempt=attempts, scale=scale.get_scale())
        rows = []
        for micro, e in enumerate(examples):
            event('micro_forward_start', **context, amp_attempt=attempts, micro=micro, task_id=e.get('task_id','synthetic'),
                  input_sha256=e['metadata']['input_sha256'], input_tokens=e['metadata']['input_tokens'])
            loss, values = span_losses(model,e)
            rows.append(dict(values, objective=float(loss.detach())))
            scale.scale(loss/4).backward()
            del loss
        scale.unscale_(opt)
        params = [p for p in model.parameters() if p.requires_grad]
        finite = all(p.grad is None or torch.isfinite(p.grad).all() for p in params)
        assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
        if not finite:
            unchanged = state_sha(adapter_state(model))
            old_scale = scale.get_scale()
            scale.step(opt); scale.update()
            assert scale.get_scale() < old_scale
            assert state_sha(adapter_state(model)) == unchanged
            assert [int(v['step']) for v in opt.state_dict()['state'].values()] == before_steps
            event('amp_skipped_update', **context, amp_attempt=attempts, before_scale=old_scale,
                  after_scale=scale.get_scale(), optimizer_unchanged=True)
            if sum(x['event']=='amp_skipped_update' for x in journal()) > P['training']['AMP']['max_skips_entire_study']:
                raise RuntimeError('AMP retry budget exhausted')
            continue
        nonzero = sum(p.grad is not None and bool(torch.count_nonzero(p.grad)) for p in params)
        assert nonzero > 0
        norm = torch.nn.utils.clip_grad_norm_(params,P['training']['grad_clip'],error_if_nonfinite=True)
        old_scale = scale.get_scale(); scale.step(opt); scale.update()
        assert scale.get_scale() >= old_scale
        states = opt.state_dict()['state']
        assert len(states) == 144
        expected_step = (before_steps[0] if before_steps else 0) + 1
        assert all(int(v['step']) == expected_step for v in states.values())
        assert all(torch.isfinite(p).all() for p in params)
        return {'loss':sum(r['objective'] for r in rows)/4,
                'primary_loss':sum(r['primary'] for r in rows)/4,
                'auxiliary_loss':sum(r.get('auxiliary',0.) for r in rows)/4,
                'task_losses':rows, 'grad_norm':float(norm), 'nonzero_gradient_tensors':nonzero,
                'amp_attempts':attempts,'amp_scale':scale.get_scale(),'optimizer_step':expected_step,
                'input_tokens':sum(e['metadata']['input_tokens'] for e in examples),
                'supervised_tokens':sum(s['end']-s['start'] for e in examples for s in e['spans'])}


def checkpoint(path, model, opt, scale, arm, step, initial_sha, frozen_sha):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    assert not Path(path).exists(), str(path)
    obj = {'kind':'Full144 LoRA tensors + optimizer/scaler/RNG; frozen base from signed assets',
           'arm':arm,'step':step,'adapter':adapter_state(model),'optimizer':opt.state_dict(),
           'scaler':scale.state_dict(),'rng':rng_state(),'initial_adapter_sha256':initial_sha,
           'frozen_numeric_sha256':frozen_sha,'protocol_sha256':sha(ROOT/'protocol.json'),
           'order_sha256':sha(ROOT/'data/order.json')}
    temporary = Path(path).with_suffix('.writing')
    torch.save(obj,temporary); os.replace(temporary,path)
    return {'path':str(Path(path).relative_to(ROOT)), 'file_sha256':sha(path),
            'adapter_sha256':state_sha(obj['adapter']),'arm':arm,'step':step}


def restore(model,opt,scale,state):
    load_adapter(model,state['adapter']); opt.load_state_dict(state['optimizer'])
    scale.load_state_dict(state['scaler']); rng_restore(state['rng']); model.zero_grad(set_to_none=True)


def snapshot(model,opt,scale):
    return {'adapter':adapter_state(model),'optimizer':copy.deepcopy(opt.state_dict()),
            'scaler':copy.deepcopy(scale.state_dict()),'rng':rng_state()}


def warm(model,proc):
    before = {n:(tensor_sha(v),str(v.dtype)) for n,v in model.state_dict().items() if '.lora_' not in n}
    biases = {n:v.detach().cpu().clone() for n,v in model.state_dict().items() if n.endswith('.bias') and '.lora_' not in n}
    im = Image.new('RGB',(440,440),(15,15,15)); ImageDraw.Draw(im).rectangle([110,110,330,330],outline=(180,180,180),width=7)
    example = prepare_images(proc,[im],'global','[[250,250,750,750]]')
    inp = {k:v.cuda() for k,v in example['inputs'].items()}
    for i in range(2):
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
            output = model(**inp,use_cache=False,logits_to_keep=1,return_dict=True)
        assert torch.isfinite(output.logits).all(); del output
        after = {n:(tensor_sha(v),str(v.dtype)) for n,v in model.state_dict().items() if '.lora_' not in n}
        if i == 0:
            changed = [n for n in before if before[n] != after[n]]
            allowed = set(read(ROOT/'data/runtime_bias_contract.json')['allowed_exact_dtype_transition_keys'])
            for n in changed:
                assert n in allowed and n in biases
                assert before[n][1]=='torch.float16' and after[n][1]=='torch.float32'
                assert torch.equal(biases[n].float(),model.state_dict()[n].detach().cpu()),n
            first = after
        else:
            assert after == first
    del inp,biases,example; torch.cuda.empty_cache()
    return {'synthetic_forwards':2,'exact_allowed_bias_dtype_promotions':changed,
            'all_other_keys_byte_unchanged':True,'second_forward_frozen_state_stable':True}
