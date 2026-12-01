(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const ns = 'http://www.w3.org/2000/svg';
  const copy = value => JSON.parse(JSON.stringify(value));
  const label = {target:'是目标',non_target:'非目标',uncertain:'不确定',unset:'待判断'};
  const S = {config:null, latest:{}, images:[], current:null, data:null, selected:null,
    dirty:false, mode:'draw', undo:[], redo:[], drag:null, view:null, who:'我的标注', busy:false,
    filters:{split:'train',status:'all',search:''}, space:false};
  const editable = target => target && (target.matches('input,textarea,select') || target.isContentEditable);
  const blank = () => ({status:'draft',coverage:'partial',image_assessment:'unset',image_reason:'',image_process:'',regions:[]});
  const clean = p => ({status:p.status,coverage:p.coverage,image_assessment:p.image_assessment,
    image_reason:p.image_reason,image_process:p.image_process,regions:copy(p.regions)});
  const active = () => S.data?.regions.find(r => r.id === S.selected);
  const key = () => `aurora-box-reason:${S.config.binding_sha256}:${S.who}:${S.current.id}`;
  function message(value, error=false) { $('message').textContent=value; $('message').classList.toggle('error',error); }
  async function api(url, options) {
    const response = await fetch(url, options);
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || '读取失败，请重试。');
    return result;
  }
  function localDraft() {
    if (!S.current || !S.dirty) return;
    try { localStorage.setItem(key(),JSON.stringify({payload:S.data,base_revision:S.latest[S.current.id]?.revision||0})); }
    catch (_) { message('浏览器草稿存储空间不足，请点“暂存”保存到本机。',true); }
  }
  function changed() {
    S.dirty=true; S.data.status='draft'; localDraft(); updateSaved();
  }
  function remember() {
    S.undo.push(copy(S.data)); if(S.undo.length>60) S.undo.shift(); S.redo=[];
  }
  function edit(fn) { remember(); fn(); changed(); render(); }
  function undo() {
    if(!S.undo.length || S.busy) return;
    S.redo.push(copy(S.data)); S.data=S.undo.pop();
    if(!active()) S.selected=S.data.regions[0]?.id||null;
    changed(); render();
  }
  function redo() {
    if(!S.redo.length || S.busy) return;
    S.undo.push(copy(S.data)); S.data=S.redo.pop();
    if(!active()) S.selected=S.data.regions[0]?.id||null;
    changed(); render();
  }
  function filtered() {
    const f=S.filters;
    return S.images.filter(image => (f.split==='all'||image.split===f.split)
      && (!f.search || (image.filename+' '+image.dates.join(' ')).toLowerCase().includes(f.search.toLowerCase()))
      && (f.status==='all'||(f.status==='complete')===(S.latest[image.id]?.payload.status==='complete')));
  }
  function stats() {
    const scope=S.images.filter(x=>S.filters.split==='all'||x.split===S.filters.split);
    const complete=scope.filter(x=>S.latest[x.id]?.payload.status==='complete').length;
    const draft=scope.filter(x=>S.latest[x.id]?.payload.status==='draft').length;
    $('progress').textContent=`已完成 ${complete} / ${scope.length} 张 · 暂存 ${draft} 张`;
    const list=filtered(); $('jump').replaceChildren();
    for(const [i,image] of list.entries()) {
      const option=document.createElement('option'); option.value=image.id;
      const status=S.latest[image.id]?.payload.status;
      option.textContent=`${i+1}. ${status==='complete'?'✓ ':status==='draft'?'◷ ':''}${image.filename}`;
      $('jump').append(option);
    }
    if(S.current) $('jump').value=S.current.id;
    const idx=list.findIndex(x=>x.id===S.current?.id);
    $('previous').disabled=idx<=0; $('next').disabled=idx<0||idx>=list.length-1;
  }
  function updateSaved() {
    const saved=S.latest[S.current?.id];
    $('saved-state').textContent=S.dirty?'有未保存修改 · 浏览器已保留草稿':saved
      ?`${saved.payload.status==='complete'?'已完成':'已暂存'} · 第 ${saved.revision} 版`
      :'本图尚未保存';
    $('undo').disabled=!S.undo.length; $('redo').disabled=!S.redo.length;
  }
  function setMode(mode) {
    if(mode==='evidence'&&!active()) { message('请先选择一个判断框。',true); return; }
    S.mode=mode;
    ['draw','select','pan'].forEach(id=>$(id).classList.toggle('active',id===mode));
    $('draw-evidence').classList.toggle('active',mode==='evidence');
    $('canvas').classList.toggle('selecting',mode==='select');
    $('canvas').classList.toggle('panning',mode==='pan');
    $('drawing-hint').textContent={draw:'在图上拖动，框住要判断的区域。',select:'点击选择框；拖动框可移动，拖动白色节点可调整大小。',
      pan:'拖动图片平移；双击可回到完整图片。',evidence:'在选中框内拖动，圈出支持你判断的关键细节。'}[mode];
  }
  function svg(tag, attrs={}) {
    const node=document.createElementNS(ns,tag);
    for(const [k,v] of Object.entries(attrs)) node.setAttribute(k,String(v));
    return node;
  }
  function rectangle(b, attrs={}) { return svg('rect',{x:b[0],y:b[1],width:b[2]-b[0],height:b[3]-b[1],...attrs}); }
  function applyView() { $('canvas').setAttribute('viewBox',S.view.join(' ')); renderCanvas(); }
  function fit() {
    if(!S.current) return;
    S.view=[0,0,S.current.width,S.current.height]; applyView();
  }
  function zoom(factor, center=null) {
    if(!S.current) return;
    const old=S.view, cx=center?.x??old[0]+old[2]/2, cy=center?.y??old[1]+old[3]/2;
    const width=Math.max(S.current.width/10,Math.min(S.current.width*1.4,old[2]*factor));
    const ratio=width/old[2];
    S.view=[cx+(old[0]-cx)*ratio,cy+(old[1]-cy)*ratio,width,old[3]*ratio]; applyView();
  }
  function renderCanvas() {
    if(!S.current) return;
    $('references').replaceChildren(); $('boxes').replaceChildren(); $('handles').replaceChildren();
    if($('show-reference').checked) for(const b of S.current.reference_boxes)
      $('references').append(rectangle(b,{class:'reference-box'}));
    const scale=S.view[2]/S.current.width;
    for(const [index,r] of S.data.regions.entries()) {
      const group=svg('g',{'data-region':r.id});
      group.append(rectangle(r.box,{class:`region-box box-${r.judgment}${S.selected===r.id?' selected':''}`}));
      const t=svg('text',{x:r.box[0]+3*scale,y:Math.max(12*scale,r.box[1]-4*scale),class:'box-label',
        'font-size':10*scale}); t.textContent=`${index+1} · ${label[r.judgment]}`; group.append(t);
      for(const b of r.evidence_boxes) group.append(rectangle(b,{class:'evidence-box'}));
      $('boxes').append(group);
    }
    const r=active();
    if(r && S.mode==='select') {
      const [x1,y1,x2,y2]=r.box;
      for(const [name,x,y] of [['nw',x1,y1],['n',(x1+x2)/2,y1],['ne',x2,y1],['e',x2,(y1+y2)/2],
        ['se',x2,y2],['s',(x1+x2)/2,y2],['sw',x1,y2],['w',x1,(y1+y2)/2]]) {
        const handle=svg('rect',{x:x-3*scale,y:y-3*scale,width:6*scale,height:6*scale,
          class:'handle','data-handle':name}); $('handles').append(handle);
      }
    }
    $('empty-tip').hidden=S.data.regions.length>0;
  }
  function renderEditor() {
    const r=active(); $('no-region').hidden=!!r; $('region-editor').hidden=!r;
    $('region-count').textContent=`${S.data.regions.length} 个框`;
    $('region-list').replaceChildren();
    for(const [i,region] of S.data.regions.entries()) {
      const button=document.createElement('button');
      button.className=`region-chip ${region.judgment}${region.id===S.selected?' active':''}`;
      button.textContent=`${i+1} · ${label[region.judgment]}${region.reason.trim()?' ✓':''}`;
      button.onclick=()=>{S.selected=region.id;setMode('select');render();};
      $('region-list').append(button);
    }
    if(r) {
      $('selected-title').textContent=`区域 ${S.data.regions.indexOf(r)+1}`;
      $('coordinates').textContent=r.box.map(x=>x.toFixed(1)).join(', ');
      document.querySelectorAll('input[name=judgment]').forEach(x=>x.checked=x.value===r.judgment);
      $('reason').value=r.reason; $('reason-count').textContent=`${r.reason.length} / 3000`;
      $('region-process').value=r.analysis_process;
      $('evidence-list').replaceChildren();
      r.evidence_boxes.forEach((b,i)=>{
        const row=document.createElement('div'); row.className='evidence-item';
        const text=document.createElement('span'); text.textContent=`细节 ${i+1} · ${b.map(v=>v.toFixed(1)).join(', ')}`;
        const remove=document.createElement('button'); remove.textContent='删除';
        remove.setAttribute('aria-label',`删除细节${i+1}`); remove.onclick=()=>edit(()=>active().evidence_boxes.splice(i,1));
        row.append(text,remove); $('evidence-list').append(row);
      });
    }
    $('image-assessment').value=S.data.image_assessment;
    $('whole-image').checked=S.data.coverage==='whole_image_checked';
    $('image-reason').value=S.data.image_reason;
    $('image-process').value=S.data.image_process;
    $('delete').disabled=!r;
  }
  function render() { renderCanvas(); renderEditor(); updateSaved(); }
  async function guard() {
    if(S.busy) return false;
    if(!S.dirty) return true;
    const dialog=$('leave-dialog'); dialog.showModal();
    return await new Promise(resolve=>{
      const finish=value=>{dialog.close();dialog.oncancel=null;resolve(value);};
      $('leave-cancel').onclick=()=>finish(false);
      $('leave-discard').onclick=()=>{
        localStorage.removeItem(key()); S.dirty=false; finish(true);
      };
      $('leave-save').onclick=async()=>{if(await save('draft')) finish(true);};
      dialog.oncancel=event=>{event.preventDefault();finish(false);};
    });
  }
  function loadImage(image) {
    if(!image) { message('这个筛选范围没有图片。',true); return; }
    S.current=image; S.selected=null; S.undo=[]; S.redo=[]; S.dirty=false;
    S.data=S.latest[image.id]?clean(S.latest[image.id].payload):blank();
    let restored=false;
    try {
      const draft=JSON.parse(localStorage.getItem(key())||'null');
      if(draft && draft.base_revision===(S.latest[image.id]?.revision||0)) {
        S.data=clean(draft.payload); S.dirty=true; restored=true;
      }
    } catch (_) { /* A damaged browser draft must not replace a saved record. */ }
    S.selected=S.data.regions[0]?.id||null;
    $('photo').setAttribute('href','/image/'+image.id);
    $('photo').setAttribute('width',image.width); $('photo').setAttribute('height',image.height);
    $('image-title').textContent=image.filename;
    $('image-role').textContent=image.split==='train'?'训练图片':'已用开发图 · 不进入训练导出';
    $('image-role').classList.toggle('development',image.split==='development');
    $('image-meta').textContent=`${image.width} × ${image.height} · ${image.dates.join('、')} · 原有参考框 ${image.reference_boxes.length} 个`;
    setMode(S.data.regions.length?'select':'draw'); fit(); render(); stats();
    message(restored?'已恢复这张图尚未保存的浏览器草稿。':'理由可以简短，但请写你真正看见的依据。');
    localStorage.setItem('aurora-box-reason-last:'+S.who,image.id);
  }
  async function navigate(id) {
    if(S.busy || !await guard()) return;
    loadImage(S.images.find(x=>x.id===id));
  }
  async function step(delta) {
    const list=filtered(),idx=list.findIndex(x=>x.id===S.current?.id);
    const image=list[idx+delta]; if(image) await navigate(image.id);
  }
  function validForComplete() {
    for(const [i,r] of S.data.regions.entries()) if(r.judgment==='unset'||!r.reason.trim()) {
      S.selected=r.id; render(); $('reason').focus(); throw new Error(`请补充区域 ${i+1} 的判断和理由，也可以先“暂存”。`);
    }
    if(S.data.image_assessment==='unset') throw new Error('请在右侧下方选择整图判断。');
    const positives=S.data.regions.filter(r=>r.judgment==='target').length;
    if(S.data.image_assessment==='target_present'&&!positives) throw new Error('选择了整图有目标，请至少确认一个目标框。');
    if(S.data.image_assessment!=='target_present'&&positives) throw new Error('已有确认的目标框，请把整图判断改为“有目标”。');
    if(S.data.image_assessment==='no_target'&&S.data.coverage!=='whole_image_checked') throw new Error('请检查完整图片，再确认“已检查整张图片”。');
    if(S.data.image_assessment==='no_target'&&S.data.regions.some(r=>r.judgment!=='non_target')) throw new Error('图内仍有不确定的区域，请将整图判断改为“无法确定”，或完成核实。');
    if(['no_target','uncertain'].includes(S.data.image_assessment)&&!S.data.image_reason.trim()) throw new Error('请填写没有目标或无法确定的整图说明。');
  }
  async function save(status) {
    if(S.busy) return false;
    try {
      if(status==='complete') validForComplete();
      S.busy=true; $('save-next').disabled=true; $('save-draft').disabled=true;
      document.querySelector('.workspace').inert=true;
      document.querySelector('.collection').inert=true;
      const payload={...copy(S.data),status};
      const imageId=S.current.id;
      const result=await api('/api/save',{method:'POST',headers:{'Content-Type':'application/json','X-Annotation-Token':S.config.token},
        body:JSON.stringify({schema_version:S.config.schema_version,annotator:S.who,image_id:imageId,
          expected_revision:S.latest[imageId]?.revision||0,request_id:crypto.randomUUID(),payload})});
      S.data=payload; S.latest[imageId]={payload:copy(payload),revision:result.revision,timestamp:result.timestamp};
      S.dirty=false; localStorage.removeItem(key()); updateSaved(); stats();
      message(status==='complete'?'已完成并保存，原有版本仍保留。':'已暂存，之后可以继续修改。');
      return true;
    } catch(error) { message(error.message,true); return false; }
    finally { S.busy=false; $('save-next').disabled=false; $('save-draft').disabled=false;
      document.querySelector('.workspace').inert=false;document.querySelector('.collection').inert=false; }
  }
  function removeRegion() {
    if(!active()) return;
    edit(()=>{S.data.regions=S.data.regions.filter(r=>r.id!==S.selected);S.selected=S.data.regions[0]?.id||null;});
  }
  function point(event) {
    const p=$('canvas').createSVGPoint(); p.x=event.clientX; p.y=event.clientY;
    return p.matrixTransform($('canvas').getScreenCTM().inverse());
  }
  const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
  const round=v=>Math.round(v*100)/100;
  function within(p, bounds) { return {x:clamp(p.x,bounds[0],bounds[2]),y:clamp(p.y,bounds[1],bounds[3])}; }
  function drawDraft(b) {
    const node=$('draft');node.hidden=false;node.setAttribute('x',b[0]);node.setAttribute('y',b[1]);
    node.setAttribute('width',b[2]-b[0]);node.setAttribute('height',b[3]-b[1]);
  }
  function panStart(event) {
    S.drag={kind:'pan',clientX:event.clientX,clientY:event.clientY,view:[...S.view]};
  }
  $('canvas').addEventListener('pointerdown',event=>{
    if(!S.current||S.busy||event.button!==0) return;
    event.preventDefault(); $('canvas').focus({preventScroll:true});
    $('canvas').setPointerCapture(event.pointerId);
    const p=within(point(event),[0,0,S.current.width,S.current.height]);
    if(S.mode==='pan'||S.space) {panStart(event);return;}
    if(S.mode==='draw'||S.mode==='evidence') {
      const bounds=S.mode==='evidence'?active().box:[0,0,S.current.width,S.current.height];
      const start=within(p,bounds); S.drag={kind:S.mode,start,bounds:[...bounds],box:null}; return;
    }
    const handle=event.target.closest('[data-handle]');
    const region=event.target.closest('[data-region]');
    if(handle&&active()) S.drag={kind:'resize',handle:handle.dataset.handle,start:p,region:copy(active()),before:copy(S.data)};
    else if(region) {
      S.selected=region.dataset.region; render();
      S.drag={kind:'move',start:p,region:copy(active()),before:copy(S.data)};
    } else {S.selected=null;render();}
  });
  $('canvas').addEventListener('pointermove',event=>{
    const d=S.drag;if(!d) return;
    if(d.kind==='pan') {
      const a=point({clientX:d.clientX,clientY:d.clientY}),b=point(event);
      S.view=[S.view[0]+a.x-b.x,S.view[1]+a.y-b.y,S.view[2],S.view[3]];
      d.clientX=event.clientX;d.clientY=event.clientY;applyView();return;
    }
    const p=within(point(event),[0,0,S.current.width,S.current.height]);
    if(d.kind==='draw'||d.kind==='evidence') {
      const end=within(p,d.bounds);
      d.box=[Math.min(d.start.x,end.x),Math.min(d.start.y,end.y),Math.max(d.start.x,end.x),Math.max(d.start.y,end.y)].map(round);
      drawDraft(d.box);return;
    }
    const r=active(),old=d.region.box;
    if(d.kind==='move') {
      const dx=clamp(p.x-d.start.x,-old[0],S.current.width-old[2]);
      const dy=clamp(p.y-d.start.y,-old[1],S.current.height-old[3]);
      r.box=old.map((v,i)=>round(v+(i%2?dy:dx)));
      r.evidence_boxes=d.region.evidence_boxes.map(b=>b.map((v,i)=>round(v+(i%2?dy:dx))));
    } else {
      const h=d.handle,b=[...old];
      if(h.includes('w')) b[0]=clamp(p.x,0,b[2]-2);
      if(h.includes('e')) b[2]=clamp(p.x,b[0]+2,S.current.width);
      if(h.includes('n')) b[1]=clamp(p.y,0,b[3]-2);
      if(h.includes('s')) b[3]=clamp(p.y,b[1]+2,S.current.height);
      r.box=b.map(round);
      r.evidence_boxes=d.region.evidence_boxes.map(ev=>[Math.max(ev[0],b[0]),Math.max(ev[1],b[1]),
        Math.min(ev[2],b[2]),Math.min(ev[3],b[3])].map(round)).filter(ev=>ev[2]-ev[0]>=2&&ev[3]-ev[1]>=2);
    }
    renderCanvas();
  });
  function pointerEnd(event,cancel=false) {
    const d=S.drag;S.drag=null;$('draft').hidden=true;
    if(!d) return;
    if(cancel) {if(d.before)S.data=d.before;render();return;}
    if(d.kind==='draw'||d.kind==='evidence') {
      const b=d.box;
      if(b&&b[2]-b[0]>=2&&b[3]-b[1]>=2) {
        if(d.kind==='evidence') {
          if(active().evidence_boxes.length>=10) {message('每个区域最多10个细节框。',true);return;}
          edit(()=>active().evidence_boxes.push(b));
        } else {
          if(S.data.regions.length>=100) {message('每张图最多100个区域。',true);return;}
          edit(()=>{const id=crypto.randomUUID();S.data.regions.push({id,box:b,judgment:'unset',reason:'',analysis_process:'',
            evidence_boxes:[],origin:'drawn_by_user',reference_index:null});S.selected=id;});
        }
        setMode('select');render();
      }
    } else if(d.before&&JSON.stringify(d.before)!==JSON.stringify(S.data)) {
      S.undo.push(d.before);S.redo=[];changed();render();
    }
    if(event&&$('canvas').hasPointerCapture(event.pointerId))$('canvas').releasePointerCapture(event.pointerId);
  }
  $('canvas').addEventListener('pointerup',e=>pointerEnd(e));
  $('canvas').addEventListener('pointercancel',e=>pointerEnd(e,true));
  $('canvas').addEventListener('wheel',e=>{e.preventDefault();zoom(e.deltaY>0?1.15:1/1.15,point(e));},{passive:false});
  $('canvas').addEventListener('dblclick',e=>{e.preventDefault();fit();});
  document.addEventListener('keydown',e=>{
    if(editable(e.target)||$('leave-dialog').open||!S.current) return;
    if(e.key===' ') {e.preventDefault();S.space=true;}
    if(e.key.toLowerCase()==='n') setMode('draw');
    if(e.key.toLowerCase()==='v') {setMode('select');renderCanvas();}
    if(e.key==='Delete'||e.key==='Backspace') {e.preventDefault();removeRegion();}
    if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='z') {e.preventDefault();e.shiftKey?redo():undo();}
    if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='y') {e.preventDefault();redo();}
  });
  document.addEventListener('keyup',e=>{if(e.key===' ')S.space=false;});
  window.addEventListener('blur',()=>{S.space=false;});
  window.addEventListener('beforeunload',e=>{if(S.dirty){localDraft();e.preventDefault();e.returnValue='';}});
  ['draw','select','pan'].forEach(id=>$(id).onclick=()=>{setMode(id);renderCanvas();});
  $('draw-evidence').onclick=()=>{setMode('evidence');renderCanvas();};
  $('undo').onclick=undo;$('redo').onclick=redo;$('delete').onclick=removeRegion;
  $('fit').onclick=fit;$('zoom-in').onclick=()=>zoom(.8);$('zoom-out').onclick=()=>zoom(1.25);
  $('focus-mode').onclick=()=>{
    document.body.classList.toggle('focus-mode');
    $('focus-mode').textContent=document.body.classList.contains('focus-mode')?'退出专注':'专注标注';
    renderCanvas();
  };
  $('show-reference').onchange=renderCanvas;
  $('copy-reference').onclick=()=>{
    const used=new Set(S.data.regions.filter(r=>r.origin==='copied_reference').map(r=>r.reference_index));
    const fresh=S.current.reference_boxes.map((b,i)=>({b,i})).filter(x=>!used.has(x.i));
    if(!fresh.length){message('没有尚未复制的旧框。旧框只是参考，不代表新的确认。');return;}
    edit(()=>{for(const {b,i} of fresh) S.data.regions.push({id:crypto.randomUUID(),box:[...b],judgment:'unset',
      reason:'',analysis_process:'',evidence_boxes:[],origin:'copied_reference',reference_index:i});S.selected=S.data.regions.at(-fresh.length).id;});
    setMode('select');render();message(`已复制 ${fresh.length} 个参考框。请逐个检查位置、选择判断并填写理由。`);
  };
  document.querySelectorAll('input[name=judgment]').forEach(input=>input.onchange=()=>{
    if(active()) edit(()=>{active().judgment=input.value;});
  });
  function textInput(id, setter, oninput=null) {
    let started=false;
    $(id).addEventListener('focus',()=>{started=false;});
    $(id).addEventListener('input',()=>{
      if(!started){remember();started=true;}setter($(id).value);changed();if(oninput)oninput();
    });
    $(id).addEventListener('blur',()=>{started=false;
      document.querySelectorAll('.region-chip').forEach((button,i)=>{
        const r=S.data.regions[i];if(r)button.textContent=`${i+1} · ${label[r.judgment]}${r.reason.trim()?' ✓':''}`;
      });
    });
  }
  textInput('reason',value=>{if(active())active().reason=value;},()=>{$('reason-count').textContent=`${$('reason').value.length} / 3000`;});
  textInput('image-reason',value=>{S.data.image_reason=value;});
  textInput('region-process',value=>{if(active())active().analysis_process=value;});
  textInput('image-process',value=>{S.data.image_process=value;});
  $('image-assessment').onchange=()=>edit(()=>{S.data.image_assessment=$('image-assessment').value;});
  $('whole-image').onchange=()=>edit(()=>{S.data.coverage=$('whole-image').checked?'whole_image_checked':'partial';});
  $('save-draft').onclick=()=>save('draft');
  $('save-next').onclick=async()=>{
    const list=filtered(),idx=list.findIndex(x=>x.id===S.current?.id),next=list[idx+1];
    if(await save('complete')) {
      if(next) loadImage(next);
      else message('当前范围已到最后一张。记录已保存，可以导出或稍后继续。');
    }
  };
  $('previous').onclick=()=>step(-1);$('next').onclick=()=>step(1);
  $('jump').onchange=async()=>{const id=$('jump').value;if(!await guard()){$('jump').value=S.current.id;return;}loadImage(S.images.find(x=>x.id===id));};
  async function filtersChanged() {
    if(!await guard()) {
      $('split-filter').value=S.filters.split;$('status-filter').value=S.filters.status;$('search').value=S.filters.search;return;
    }
    const proposed={split:$('split-filter').value,status:$('status-filter').value,search:$('search').value.trim()};
    const old=S.filters;S.filters=proposed;const list=filtered();
    if(!list.length){S.filters=old;$('split-filter').value=old.split;$('status-filter').value=old.status;$('search').value=old.search;
      message('此筛选范围没有图片，已保留当前范围。');return;}
    loadImage(list.find(x=>x.id===S.current?.id)||list[0]);
  }
  $('split-filter').onchange=filtersChanged;$('status-filter').onchange=filtersChanged;$('search').onchange=filtersChanged;
  $('search').onkeydown=e=>{if(e.key==='Enter'){e.preventDefault();filtersChanged();}};
  $('switch-user').onclick=async()=>{
    if(!await guard())return;
    const value=$('annotator').value.trim();
    try {
      const result=await api('/api/state?annotator='+encodeURIComponent(value));
      S.who=value;S.latest=result.latest;localStorage.setItem('aurora-box-reason-who',value);
      loadImage(filtered().find(x=>S.latest[x.id]?.payload.status!=='complete')||filtered()[0]);
    } catch(error){message(error.message,true);$('annotator').value=S.who;}
  };
  $('help-toggle').onclick=()=>{$('help').hidden=!$('help').hidden;$('help-toggle').setAttribute('aria-expanded',String(!$('help').hidden));};
  function download(url) {
    if(S.dirty){message('导出只包含已保存记录；请先暂存或完成保存，再导出。',true);return;}
    const a=document.createElement('a');a.href=url+'?annotator='+encodeURIComponent(S.who);a.download='';a.click();
  }
  $('export').onclick=()=>download('/api/export');$('training-export').onclick=()=>download('/api/training-export');
  async function boot() {
    try {
      S.config=await api('/api/config');S.images=S.config.images;
      $('qa').hidden=!S.config.test_mode;
      S.who=localStorage.getItem('aurora-box-reason-who')||'我的标注';$('annotator').value=S.who;
      S.latest=(await api('/api/state?annotator='+encodeURIComponent(S.who))).latest;
      const last=localStorage.getItem('aurora-box-reason-last:'+S.who);
      loadImage(filtered().find(x=>x.id===last)||filtered().find(x=>S.latest[x.id]?.payload.status!=='complete')||filtered()[0]);
    } catch(error){message('载入失败：'+error.message,true);}
  }
  boot();
})();
