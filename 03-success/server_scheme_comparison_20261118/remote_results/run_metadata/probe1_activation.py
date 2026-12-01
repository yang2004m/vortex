import argparse,json
import numpy as np
import torch
from PIL import ImageFilter
from new_common import *
parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['instruct','embedding']);args=parser.parse_args();torch.set_num_threads(8)
FOLDER=OUT/'activation_inputs';FOLDER.mkdir(exist_ok=True)
def perturb(im):
    im=im.resize((max(32,round(im.width*224/max(im.size))),max(32,round(im.height*224/max(im.size)))))
    a=np.array(im,dtype=float);blur=np.array(im.filter(ImageFilter.GaussianBlur(5)),dtype=float);h,w=a.shape[:2];yy,xx=np.mgrid[:h,:w];alpha=np.clip((.3**2-((xx+.5)/w-.5)**2-((yy+.5)/h-.5)**2)/.04,0,1)[...,None]
    offset=(alpha*(a-blur)).sum((0,1))/np.maximum(alpha.sum(),1);edited=Image.fromarray(np.clip(np.rint(a+alpha*(blur+offset-a)),0,255).astype('uint8'))
    return im,edited
def positions(inputs,model,im):
    grid=inputs['image_grid_thw'][0].tolist();_,h,w=grid;merge=model.config.vision_config.spatial_merge_size;h//=merge;w//=merge
    ids=(inputs['input_ids'][0]==model.config.image_token_id).nonzero().flatten();assert len(ids)==h*w
    yy,xx=np.mgrid[:h,:w];dist=(((xx+.5)/w-.5)**2+((yy+.5)/h-.5)**2).ravel();n=min(4,max(1,len(ids)//8));target=np.argsort(dist)[:n]
    grey=np.array(im.convert('L').resize((w,h)),dtype=float).ravel();outer=np.flatnonzero(dist>=np.median(dist));outer=outer[np.argsort(np.abs(grey[outer]-grey[target].mean()))[:n]]
    assert len(target)==len(outer) and len(set(target)&set(outer))==0
    return {'target':ids[target],'outer':ids[outer]}
def hook_restore(layer,seq,pos,value):
    def hook(module,args):
        if args[0].shape[1]!=seq:return
        h=args[0].clone();h[:,pos]=value;return (h,*args[1:])
    return layer.register_forward_pre_hook(hook)
if args.stage=='instruct':
    cases=json.loads((OUT/'relation_cases.json').read_text(encoding='utf-8'))[:24];model,processor=load_instruct();ls=language_layers(model);layers=sorted(set([3,len(ls)//2,len(ls)-1]));records=[]
    prompt='请只根据可见图像，用两句中文描述亮带的形状、局部弯折和相邻亮带的关系。连接不清楚时明确说明。不要推断运动或物理成因。'
    def generate(inputs,capture=None,gp=None,restore=None):
        handles=[];states={}
        if capture:
            for l in capture:
                def pre(module,args,l=l):
                    if args[0].shape[1]==inputs.input_ids.shape[1]:states[l]={k:args[0][:,ix].detach().clone() for k,ix in gp.items()}
                handles.append(ls[l].register_forward_pre_hook(pre))
        if restore:
            l,pos,val=restore;handles.append(hook_restore(ls[l],inputs.input_ids.shape[1],pos,val))
        try:
            with torch.inference_mode():output=model.generate(**inputs,max_new_tokens=192,do_sample=False,temperature=None,top_p=None,top_k=None)
            text=processor.decode(output[0,inputs.input_ids.shape[1]:],skip_special_tokens=True).strip()
        finally:
            for h in handles:h.remove()
        eos=model.generation_config.eos_token_id;eos=[eos] if isinstance(eos,int) else eos
        assert any(t in output[0,inputs.input_ids.shape[1]:].tolist() for t in eos),'truncated caption'
        return text,states
    for n,c in enumerate(cases):
        clean,blur=perturb(image(c['asset']));cleanpath=FOLDER/f'{n:02d}_clean.png';blurpath=FOLDER/f'{n:02d}_blur.png';clean.save(cleanpath);blur.save(blurpath)
        a=batch_inputs(processor,[clean],[prompt]);b=batch_inputs(processor,[blur],[prompt]);assert torch.equal(a.input_ids,b.input_ids) and torch.equal(a.image_grid_thw,b.image_grid_thw);gp=positions(b,model,clean)
        tc,cs=generate(a,layers,gp);tb,bs=generate(b,layers,gp);identity,_=generate(b,restore=(layers[0],gp['target'],bs[layers[0]]['target']));assert identity==tb,'identity restoration changed greedy caption'
        item={'id':c['id'],'description':c['description'],'clean':str(cleanpath),'blur':str(blurpath),'caption_clean':tc,'caption_blur':tb,'identity_equal':identity==tb,'positions':{k:v.tolist() for k,v in gp.items()},'layers':{}}
        for l in layers:
            target,_=generate(b,restore=(l,gp['target'],cs[l]['target']));outer,_=generate(b,restore=(l,gp['outer'],cs[l]['outer']))
            item['layers'][str(l)]={'target_caption':target,'outer_caption':outer,'target_changed':target!=tb,'outer_changed':outer!=tb,'target_delta_norm':float((cs[l]['target']-bs[l]['target']).float().norm()),'outer_delta_norm':float((cs[l]['outer']-bs[l]['outer']).float().norm())}
        records.append(item);save('probe1_instruct.json',{'intervention':'Center-of-crop blur, brightness-adjusted; location is a proxy, not a verified inward-return edit.','records':records,'layers':layers,'n_cases':len(cases)})
        print('ACTIVATION_INSTRUCT',n+1,len(cases),flush=True)
else:
    data=json.loads((OUT/'probe1_instruct.json').read_text(encoding='utf-8'));model=load_embedder();ls=model.model.model.language_model.layers;layers=[3,len(ls)//2,len(ls)-1];records=[]
    def batch(im,text):return {k:v.to('cuda') for k,v in model._preprocess_inputs([model.format_model_input(image=im,text=text)]).items()}
    def project(inputs):
        with torch.inference_mode():out=model.model(**inputs,use_cache=False);v=model._pooling_last(out.last_hidden_state,inputs['attention_mask']);return torch.nn.functional.normalize(v.float(),dim=-1)
    for n,c in enumerate(data['records']):
        reference=torch.tensor(encode(model,[{'text':c['description']}])[0],device='cuda');clean=image(c['clean']);blur=image(c['blur']);rows=[]
        for il,el in zip(data['layers'],layers):
            captions={'00':c['caption_blur'],'10':c['layers'][str(il)]['target_caption'],'outer_text':c['layers'][str(il)]['outer_caption']};scores={};norms={}
            for kind,text in captions.items():
                before=batch(blur,text);source=batch(clean,text);assert torch.equal(before['input_ids'],source['input_ids']);gp=positions(before,model.model,clean);donor={}
                def capture(module,args):donor.update({k:args[0][:,ix].detach().clone() for k,ix in gp.items()})
                h=ls[el].register_forward_pre_hook(capture);project(source);h.remove();base=project(before);scores[kind]=float((base@reference).item())
                if kind in ['00','10']:
                    for pos in (['target','outer'] if kind=='00' else ['target']):
                        h=hook_restore(ls[el],before['input_ids'].shape[1],gp[pos],donor[pos]);v=project(before);h.remove();key=('01' if kind=='00' else '11') if pos=='target' else 'outer_visual';scores[key]=float((v@reference).item());norms[key]=float((v-base).norm())
            rows.append({'instruct_layer':il,'embedding_layer':el,'scores':scores,'embedding_delta_norms':norms,'text_effect':scores['10']-scores['00'],'visual_effect':scores['01']-scores['00'],'joint_effect':scores['11']-scores['00'],'interaction':scores['11']-scores['10']-scores['01']+scores['00'],'target_minus_outer_visual_effect':scores['01']-scores['outer_visual']})
        records.append({'id':c['id'],'layers':rows});save('probe1_embedding.json',{'n_cases':len(records),'records':records,'score':'Cosine of mixed image-caption representation with its original JSON description; not detector AP.','limitations':['Center blur is not a verified relation edit','No full detector candidates in this causal-wiring test','Single exploratory held-out subset; no morphology-specific causal conclusion']});print('ACTIVATION_EMBED',n+1,len(data['records']),flush=True)
