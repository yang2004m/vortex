import {clientToImage, clampPoint, drawnBox, moveBox, resizeBox, validBox} from './geometry.mjs';

const $ = id => document.getElementById(id);
const svgNS = 'http://www.w3.org/2000/svg';
const state = {manifest: null, detail: null, queue: [], currentId: null, boxes: [], selected: -1,
  decision: 'unreviewed', noTarget: false, full: false, dirty: false, mode: 'select', zoom: 1,
  drag: null, busy: false, imageReady: false};
let toastTimer;
const clone = value => JSON.parse(JSON.stringify(value));
const rounded = number => Math.round(number * 10) / 10;
const statusNames = {unreviewed: '待审', needs_review: '已保存 · 待补查', approved_complete: '整图审查完成'};
const decisionNames = {unreviewed: '尚未选择结论', target_present: '已选择：有目标，采用当前框', no_target: '已明确确认：本图无目标', uncertain: '已选择：看不清 / 待定'};

function toast(message, error = false) {
  clearTimeout(toastTimer);
  $('toast').textContent = message;
  $('toast').classList.toggle('error', error);
  $('toast').hidden = false;
  toastTimer = setTimeout(() => {$('toast').hidden = true;}, error ? 6500 : 3800);
}
async function api(url, options) {
  const response = await fetch(url, options);
  const body = await response.json();
  if (!response.ok) throw new Error(body.error || '本地服务暂时无法响应。');
  return body;
}
function setDirty(resetFull = false) {
  state.dirty = true;
  if (resetFull) state.full = false;
  updateDecision();
}
function updateDecision() {
  $('decision-label').textContent = decisionNames[state.decision];
  $('full-check').checked = state.full;
  $('accept').classList.toggle('active', state.decision === 'target_present');
  $('no-target').classList.toggle('active', state.decision === 'no_target');
  $('uncertain').classList.toggle('active', state.decision === 'uncertain');
  $('dirty-status').textContent = state.dirty ? '有未保存修改' : (state.detail?.latest_review ? `已保存第 ${state.detail.latest_review.revision} 版` : '尚无修改');
  const ready = state.full && ((state.decision === 'target_present' && state.boxes.length && state.boxes.every(b => b.certainty === 'clear')) || (state.decision === 'no_target' && state.noTarget && !state.boxes.length));
  $('eligibility').textContent = ready ? '保存后，本图将进入“整图审查完成”结果。' : (state.boxes.some(b => b.certainty === 'suspected') ? '仍有疑似框，本图会保留为待审。' : '完成明确判定并检查整图后，才会进入已完成结果。');
  $('save').disabled = state.busy || !state.detail || !state.imageReady || !!state.detail.proposal_conflict || state.detail.proposal_source_matches === false;
  $('delete-box').disabled = state.selected < 0;
}
function buildQueue() {
  if (!state.manifest) return;
  const filter = $('filter').value;
  const first = new Set(state.manifest.first_batch_indices);
  state.queue = state.manifest.records.filter(r => filter === 'all' ||
    (filter === 'first20' && first.has(r.index)) ||
    (filter === 'pending' && r.review_status !== 'approved_complete') ||
    (filter === 'uncertain' && r.uncertain));
  updateNavigation();
}
function updateNavigation() {
  const pos = state.queue.findIndex(r => r.id === state.currentId);
  $('queue-position').textContent = state.queue.length ? `${Math.max(0,pos+1)} / ${state.queue.length} 张` : '当前范围没有图片';
  $('prev').disabled = state.busy || pos <= 0;
  $('next').disabled = state.busy || !state.queue.length || (pos >= state.queue.length-1);
  $('jump').max = state.manifest?.total || 321;
}
async function refreshManifest() {
  state.manifest = await api('/api/manifest');
  if (state.manifest.is_synthetic_fixture) {
    $('scope-note').textContent = '合成样例：仅用于验证审查界面，不属于 321 张实际图片。';
    document.title = '合成样例 · 候选框审查测试';
  }
  $('complete-count').textContent = state.manifest.approved_complete;
  $('progress-label').textContent = `/ ${state.manifest.total} 张整图审查完成`;
  $('proposal-count').textContent = `已到达 ${state.manifest.proposal_count} 张候选建议`;
  $('filter').options[1].textContent = `全部 ${state.manifest.total} 张`;
  buildQueue();
}
function allowLeave() {
  return !state.dirty || window.confirm('本图有未保存修改。继续切换会放弃这些修改，是否继续？');
}
function clearEmpty() {
  state.detail = null;
  state.currentId = null;
  state.boxes = [];
  state.selected = -1;
  state.dirty = false;
  state.imageReady = false;
  $('image-svg').hidden = true;
  $('empty-message').hidden = false;
  $('image-title').textContent = '当前范围没有图片';
  $('image-meta').textContent = '';
  $('proposal-notes').textContent = '';
  $('proposal-status').textContent = '无图片';
  renderBoxes();
  updateDecision();
  updateNavigation();
}
async function loadImage(id, guard = true) {
  if (state.busy || (guard && !allowLeave())) return;
  state.busy = true;
  updateDecision();
  updateNavigation();
  try {
    const detail = await api(`/api/item/${encodeURIComponent(id)}`);
    state.detail = detail;
    state.currentId = id;
    state.selected = -1;
    state.drag = null;
    state.zoom = 1;
    state.imageReady = false;
    const saved = detail.latest_review;
    state.boxes = clone(saved ? saved.boxes : (detail.proposal?.boxes || []));
    state.decision = saved?.decision || 'unreviewed';
    state.noTarget = saved?.no_target_explicit === true;
    state.full = saved?.full_image_checked === true;
    state.dirty = false;
    $('review-note').value = saved?.notes || '';
    $('show-proposal').checked = false;
    if (saved?.reviewer) $('reviewer').value = saved.reviewer;
    const image = detail.image;
    $('jump').value = image.index;
    $('image-title').textContent = `${String(image.index).padStart(3,'0')} · ${image.filename}`;
    $('image-meta').textContent = `原图 ${image.width} × ${image.height} 像素`;
    $('saved-status').textContent = statusNames[saved?.status || 'unreviewed'];
    $('saved-status').className = `badge ${saved?.status === 'approved_complete' ? 'complete' : ''}`;
    const proposal = detail.proposal;
    $('proposal-status').textContent = !proposal ? '候选尚未到达' : ({candidate:'有目标建议',uncertain:'存在疑点',no_target_suggested:'未见明确目标建议'}[proposal.status] || '待审建议');
    $('proposal-status').className = `badge ${proposal?.status === 'uncertain' ? 'warn' : ''}`;
    $('proposal-notes').textContent = !proposal ? '候选仍在补齐。可稍后刷新，也可直接人工画框审查。' :
      (Array.isArray(proposal.notes) ? proposal.notes.join('\n') : (typeof proposal.notes === 'string' ? proposal.notes : JSON.stringify(proposal.notes || '')));
    if (proposal?.status === 'no_target_suggested') $('proposal-notes').textContent += '\n这只是候选建议，仍需人工确认是否无目标。';
    const warnings = [];
    if (detail.proposal_conflict) warnings.push('该图的候选存在冲突，保存已暂停。请先核对候选。');
    if (detail.proposal_source_matches === false) warnings.push('候选与原图版本不一致，保存已暂停。');
    if (detail.proposal_load_errors?.length) warnings.push('部分候选文件尚未完整读取，可稍后刷新。');
    if (saved && (saved.proposal_version?.fingerprint || null) !== (detail.proposal_version?.fingerprint || null)) warnings.push('本图候选在上次审查后有更新。当前显示已保存的人类审查，请与最新建议核对。');
    $('load-warning').hidden = warnings.length === 0;
    $('load-warning').textContent = warnings.join('\n');
    $('image-svg').hidden = false;
    $('empty-message').hidden = true;
    $('image-svg').setAttribute('viewBox', `0 0 ${image.width} ${image.height}`);
    $('source-image').setAttribute('width', image.width);
    $('source-image').setAttribute('height', image.height);
    // Clear the old source first so a failed image cannot be mistaken for this image.
    $('source-image').removeAttribute('href');
    $('source-image').setAttribute('href', `/api/image/${encodeURIComponent(id)}?sha=${image.sha256}`);
    setMode('select');
    applyZoom();
    renderBoxes();
  } catch (error) {
    toast(error.message, true);
  } finally {
    state.busy = false;
    updateDecision();
    updateNavigation();
  }
}
$('source-image').addEventListener('load', () => {state.imageReady = true; updateDecision();});
$('source-image').addEventListener('error', () => {state.imageReady = false; updateDecision(); toast('原图未能读取，已暂停保存。', true);});

function el(name, attrs = {}) {
  const node = document.createElementNS(svgNS, name);
  for (const [key,value] of Object.entries(attrs)) node.setAttribute(key,value);
  return node;
}
function renderBoxes() {
  const layer = $('boxes-layer');
  layer.replaceChildren();
  layer.style.display = $('show-boxes').checked ? '' : 'none';
  if (state.detail) {
    const {width,height} = state.detail.image;
    const handleSize = Math.max(width / Math.max($('image-svg').getBoundingClientRect().width,1) * 9, 3);
    if ($('show-proposal').checked) {
      for (const box of state.detail.proposal?.boxes || []) {
        const [x1,y1,x2,y2] = box.xyxy;
        layer.append(el('rect',{x:x1,y:y1,width:x2-x1,height:y2-y1,fill:'none',stroke:'#7dafff','stroke-width':2,'stroke-dasharray':'3 5','vector-effect':'non-scaling-stroke','pointer-events':'none'}));
      }
    }
    state.boxes.forEach((box,index) => {
      const [x1,y1,x2,y2] = box.xyxy;
      const selected = index === state.selected;
      layer.append(el('rect',{x:x1,y:y1,width:x2-x1,height:y2-y1,class:`box-shape ${box.certainty} ${selected?'selected':''}`,'data-box':index}));
      const labelHeight = handleSize * 1.65, labelWidth = handleSize * 3;
      const labelY = Math.max(0,y1-labelHeight);
      layer.append(el('rect',{x:x1,y:labelY,width:labelWidth,height:labelHeight,fill:box.certainty==='suspected'?'#ffd05d':'#4df1dd','pointer-events':'none'}));
      const text = el('text',{x:x1+handleSize*.35,y:labelY+labelHeight*.75,'font-size':handleSize*1.1,class:'box-label'});
      text.textContent = index+1;
      layer.append(text);
      if (selected) {
        for (const [handle,x,y] of [['nw',x1,y1],['n',(x1+x2)/2,y1],['ne',x2,y1],['e',x2,(y1+y2)/2],['se',x2,y2],['s',(x1+x2)/2,y2],['sw',x1,y2],['w',x1,(y1+y2)/2]]) {
          const h = el('rect',{x:x-handleSize/2,y:y-handleSize/2,width:handleSize,height:handleSize,class:'handle','data-box':index,'data-handle':handle});
          h.style.cursor = `${handle}-resize`;
          layer.append(h);
        }
      }
    });
  }
  renderList();
  renderEditor();
  updateDecision();
}
function renderList() {
  const list = $('box-list');
  list.replaceChildren();
  $('box-count').textContent = state.boxes.length;
  $('no-box-note').hidden = state.boxes.length > 0;
  state.boxes.forEach((box,index) => {
    const row = document.createElement('div');
    row.className = `box-item ${state.selected===index?'selected':''}`;
    row.tabIndex = 0;
    const number = document.createElement('span'); number.className = 'box-number'; number.textContent = index+1;
    const detail = document.createElement('div'); detail.className = 'box-detail';
    const label = document.createElement('span'); label.className = 'box-certainty'; label.textContent = box.certainty === 'suspected' ? '疑似 / 待核对' : '清晰可辨';
    const coords = document.createElement('small'); coords.textContent = box.xyxy.map(rounded).join(', ');
    detail.append(label,coords);
    const remove = document.createElement('button'); remove.type = 'button'; remove.textContent = '删除';
    remove.addEventListener('click', event => {event.stopPropagation(); deleteBox(index);});
    row.addEventListener('click', () => {state.selected = index; renderBoxes();});
    row.addEventListener('keydown', event => {if(event.key==='Enter') {state.selected=index;renderBoxes();}});
    row.append(number,detail,remove); list.append(row);
  });
}
function renderEditor() {
  const box = state.boxes[state.selected];
  $('box-editor').hidden = !box;
  if (!box) return;
  ['x1','y1','x2','y2'].forEach((key,index) => {$(key).value = rounded(box.xyxy[index]); $(key).min=0; $(key).max=index%2===0?state.detail.image.width:state.detail.image.height;});
  $('certainty').value = box.certainty;
  // Do not interrupt typing a note during an unrelated render.
  if (document.activeElement !== $('box-note')) $('box-note').value = box.note || '';
}
function changedBoxes() {
  if (state.decision === 'no_target') {state.decision='unreviewed'; state.noTarget=false;}
  setDirty(true);
}
function deleteBox(index) {
  if (index<0 || index>=state.boxes.length) return;
  state.boxes.splice(index,1);
  state.selected = Math.min(index,state.boxes.length-1);
  if (!state.boxes.length && state.decision==='target_present') state.decision='unreviewed';
  changedBoxes(); renderBoxes();
}
function setMode(mode) {
  state.mode=mode;
  $('draw-mode').classList.toggle('active',mode==='draw');
  $('select-mode').classList.toggle('active',mode==='select');
  $('image-svg').classList.toggle('drawing',mode==='draw');
}
function applyZoom() {
  $('image-svg').style.width=`${state.zoom*100}%`;
  $('zoom-label').textContent=`${Math.round(state.zoom*100)}%`;
  renderBoxes();
}
function point(event) {
  const {width,height}=state.detail.image;
  return clampPoint(clientToImage(event.clientX,event.clientY,$('image-svg').getBoundingClientRect(),width,height),width,height);
}
$('image-svg').addEventListener('pointerdown', event => {
  if (event.button!==0 || !state.detail || !state.imageReady || state.busy) return;
  const p = point(event);
  const boxIndex = event.target.getAttribute('data-box');
  const handle = event.target.getAttribute('data-handle');
  if (state.mode==='draw') {
    if (!$('show-boxes').checked) {$('show-boxes').checked=true;}
    const index=state.boxes.length;
    state.boxes.push({xyxy:[p.x,p.y,p.x,p.y],label:'auroral_vortex',certainty:'clear',note:''});
    state.selected=index;
    state.drag={type:'draw',start:p,index,beforeDirty:state.dirty};
  } else if (boxIndex!==null && $('show-boxes').checked) {
    state.selected=Number(boxIndex);
    state.drag={type:handle?'resize':'move',handle,start:p,index:state.selected,original:[...state.boxes[state.selected].xyxy],changed:false};
  } else {
    state.selected=-1;
    renderBoxes(); return;
  }
  event.preventDefault();
  $('image-svg').setPointerCapture(event.pointerId);
  renderBoxes();
});
$('image-svg').addEventListener('pointermove',event => {
  if (!state.detail) return;
  const p=point(event);
  $('coordinate-label').textContent=`x ${rounded(p.x)} · y ${rounded(p.y)}`;
  const drag=state.drag;
  if(!drag) return;
  const {width,height}=state.detail.image;
  let coords;
  if (drag.type==='draw') coords=drawnBox(drag.start,p,width,height);
  else if (drag.type==='move') coords=moveBox(drag.original,p.x-drag.start.x,p.y-drag.start.y,width,height);
  else coords=resizeBox(drag.original,drag.handle,p,width,height);
  drag.changed=true;
  state.boxes[drag.index].xyxy=coords.map(rounded);
  renderBoxes();
});
function finishPointer(event, cancelled=false) {
  const drag=state.drag;
  if(!drag) return;
  if (drag.type==='draw') {
    const box=state.boxes[drag.index].xyxy;
    if(cancelled || box[2]-box[0]<2 || box[3]-box[1]<2) {state.boxes.splice(drag.index,1);state.selected=-1;}
    else changedBoxes();
  } else if(cancelled) state.boxes[drag.index].xyxy=drag.original;
  else if(drag.changed && JSON.stringify(drag.original)!==JSON.stringify(state.boxes[drag.index].xyxy)) changedBoxes();
  state.drag=null;
  if ($('image-svg').hasPointerCapture(event.pointerId)) $('image-svg').releasePointerCapture(event.pointerId);
  renderBoxes();
}
$('image-svg').addEventListener('pointerup',event=>finishPointer(event));
$('image-svg').addEventListener('pointercancel',event=>finishPointer(event,true));
['x1','y1','x2','y2'].forEach(key=>$(key).addEventListener('change',()=>{
  if(state.selected<0 || !state.detail) return;
  const coords=['x1','y1','x2','y2'].map(k=>Number($(k).value));
  const {width,height}=state.detail.image;
  if(!validBox(coords,width,height)) {toast('坐标需在原图内，且左小于右、上小于下。',true);renderEditor();return;}
  state.boxes[state.selected].xyxy=coords;
  changedBoxes();renderBoxes();
}));
$('certainty').addEventListener('change',()=>{if(state.selected>=0){state.boxes[state.selected].certainty=$('certainty').value;changedBoxes();renderBoxes();}});
$('box-note').addEventListener('input',()=>{if(state.selected>=0){state.boxes[state.selected].note=$('box-note').value;setDirty();}});
$('review-note').addEventListener('input',()=>setDirty());
$('reviewer').addEventListener('input',()=>setDirty());
$('full-check').addEventListener('change',()=>{
  if($('full-check').checked && state.decision==='unreviewed') {toast('请先选择人工结论，再确认整图已查漏。',true);$('full-check').checked=false;return;}
  state.full=$('full-check').checked;setDirty();
});
$('accept').addEventListener('click',()=>{
  if(!state.detail) return;
  if(!state.boxes.length) {toast('当前没有框。请画框，或单独选择“确认无目标”。',true);return;}
  state.decision='target_present';state.noTarget=false;setDirty();
});
$('no-target').addEventListener('click',()=>{
  if(!state.detail || !state.imageReady) return;
  if(!window.confirm('确认已查看本图，且本图没有极光涡旋目标？当前编辑框将被清空，原始候选仍会保留。'))return;
  state.boxes=[];state.selected=-1;state.decision='no_target';state.noTarget=true;state.full=false;setDirty();renderBoxes();
});
$('uncertain').addEventListener('click',()=>{if(state.detail){state.decision='uncertain';state.noTarget=false;state.full=false;setDirty();}});
async function saveReview() {
  if(state.busy || !state.detail || !state.imageReady) return;
  if(state.drag) {toast('请先完成当前框的调整。',true);return;}
  state.busy=true;updateDecision();updateNavigation();
  try {
    const d=state.detail;
    const body={source_sha256:d.image.sha256,proposal_fingerprint:d.proposal_version?.fingerprint||null,
      base_revision:d.latest_review?.revision||0,decision:state.decision,no_target_explicit:state.noTarget,
      full_image_checked:state.full,boxes:state.boxes,notes:$('review-note').value,reviewer:$('reviewer').value.trim()||'人工审查'};
    const result=await api(`/api/reviews/${encodeURIComponent(state.currentId)}`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
    state.detail.latest_review=result.review;
    state.dirty=false;
    $('saved-status').textContent=statusNames[result.review.status];
    $('saved-status').className=`badge ${result.review.status==='approved_complete'?'complete':''}`;
    await refreshManifest();
    toast(result.review.status==='approved_complete'?'已保存，整图审查完成。':'已保存为待审记录，尚未进入完成结果。');
  } catch(error) {toast(error.message,true);}
  finally {state.busy=false;updateDecision();updateNavigation();}
}
function step(delta) {
  const pos=state.queue.findIndex(r=>r.id===state.currentId);
  const next=state.queue[pos+delta];
  if(next)loadImage(next.id);
}
$('prev').addEventListener('click',()=>step(-1));$('next').addEventListener('click',()=>step(1));
function jump() {
  const index=Number($('jump').value);
  const item=state.manifest?.records.find(r=>r.index===index);
  if(!item){toast('请输入清单中的图片编号。',true);return;}
  if(!state.queue.some(r=>r.id===item.id)) {if(!allowLeave())return;$('filter').value='all';lastFilter='all';buildQueue();loadImage(item.id,false);}
  else loadImage(item.id);
}
$('jump-button').addEventListener('click',jump);$('jump').addEventListener('keydown',e=>{if(e.key==='Enter')jump();});
let lastFilter=$('filter').value;
$('filter').addEventListener('change',()=>{
  if(state.busy || !allowLeave()){$('filter').value=lastFilter;return;}
  lastFilter=$('filter').value;buildQueue();
  if(state.queue.length)loadImage(state.queue.some(r=>r.id===state.currentId)?state.currentId:state.queue[0].id,false);
  else clearEmpty();
});
$('refresh').addEventListener('click',async()=>{
  if(state.busy || !allowLeave())return;
  try {await refreshManifest();if(state.currentId)await loadImage(state.currentId,false);else if(state.queue.length)await loadImage(state.queue[0].id,false);else clearEmpty();toast('已刷新本次候选与审查进度。');}
  catch(error){toast(error.message,true);}
});
$('save').addEventListener('click',saveReview);
$('delete-box').addEventListener('click',()=>deleteBox(state.selected));
$('select-mode').addEventListener('click',()=>setMode('select'));
$('draw-mode').addEventListener('click',()=>setMode('draw'));
$('show-boxes').addEventListener('change',renderBoxes);
$('show-proposal').addEventListener('change',()=>{renderBoxes();if($('show-proposal').checked)toast('蓝色虚线显示原始候选，仅供对照。');});
$('restore-proposal').addEventListener('click',()=>{
  if(!state.detail?.proposal){toast('本图候选尚未到达。',true);return;}
  if(!window.confirm('用原始候选框替换当前编辑框？原人工记录会保留，整图查漏需要重新确认。'))return;
  state.boxes=clone(state.detail.proposal.boxes||[]);state.selected=-1;state.decision='unreviewed';state.noTarget=false;state.full=false;setDirty();renderBoxes();
});
$('zoom-in').addEventListener('click',()=>{state.zoom=Math.min(4,state.zoom+.25);applyZoom();});
$('zoom-out').addEventListener('click',()=>{state.zoom=Math.max(.5,state.zoom-.25);applyZoom();});
$('fit').addEventListener('click',()=>{state.zoom=1;applyZoom();});
$('export').addEventListener('click',event=>{
  if(state.dirty && !window.confirm('当前修改尚未保存。导出只会包含已保存、且整图审查完成的结果。继续导出？'))event.preventDefault();
});
document.addEventListener('keydown',event=>{
  const editing=['INPUT','TEXTAREA','SELECT'].includes(document.activeElement?.tagName);
  if((event.ctrlKey||event.metaKey)&&event.key.toLowerCase()==='s'){event.preventDefault();saveReview();return;}
  if(editing)return;
  if(event.key==='Delete'||event.key==='Backspace'){event.preventDefault();deleteBox(state.selected);}
  if(event.key==='ArrowLeft'){event.preventDefault();step(-1);}
  if(event.key==='ArrowRight'){event.preventDefault();step(1);}
  if(event.key==='Escape')setMode('select');
});
window.addEventListener('beforeunload',event=>{if(state.dirty){event.preventDefault();event.returnValue='';}});
window.addEventListener('resize',()=>{if(state.detail)renderBoxes();});
async function start() {
  try{await refreshManifest();if(state.queue.length)await loadImage(state.queue[0].id,false);else clearEmpty();}
  catch(error){toast(error.message,true);$('image-title').textContent='暂时无法读取审查清单';}
}
start();
// Refresh counts while batches arrive without changing the image being edited.
setInterval(()=>{if(!state.busy)refreshManifest().catch(()=>{});},30000);
