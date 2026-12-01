'use strict';
const $=id=>document.getElementById(id),ns='http://www.w3.org/2000/svg';
let cfg,cursor=0,latest={},who='annotator_1',payload,dirty=false,active=null,drawStart=null,saveId=null,zoomed=false;
const blank=()=>({target_presence:null,answers:Object.fromEntries(cfg.schema.claims.map(c=>[c.id,{label:null,evidence:null,comment:''}])),note:''});
function say(message,error=false){$('message').textContent=message;$('message').className=error?'error':'ok'}
async function get(path){const r=await fetch(path,{cache:'no-store'});if(!r.ok)throw Error((await r.json()).error||r.status);return r.json()}
function changed(){dirty=true;saveId=null;$('saved-state').textContent='有未保存的修改'}
function key(){return 'localEvidenceDraft:'+cfg.source_binding_sha256+':'+who+':'+cfg.cases[cursor].case_id}
function stash(){if(payload&&dirty)localStorage.setItem(key(),JSON.stringify({base_revision:latest[cfg.cases[cursor].case_id]?.revision||0,payload}))}
function bounds(){return cfg.cases[cursor].focus_box}
function redraw(){
 const f=bounds();for(const [k,v] of Object.entries({x:f[0],y:f[1],width:f[2]-f[0],height:f[3]-f[1]}))$('focus').setAttribute(k,v);
 $('evidence').replaceChildren();for(const c of cfg.schema.claims){const a=payload.answers[c.id];if(a.evidence?.kind!=='box')continue;const b=a.evidence.box,r=document.createElementNS(ns,'rect');for(const [k,v] of Object.entries({x:b[0],y:b[1],width:b[2]-b[0],height:b[3]-b[1],fill:'none',stroke:active===c.id?'#ffce35':'#bb9a52','stroke-width':active===c.id?2.5:1.5}))r.setAttribute(k,v);$('evidence').appendChild(r)}
 for(const c of cfg.schema.claims){const card=$('claim-'+c.id),a=payload.answers[c.id];card.classList.toggle('active',active===c.id);card.querySelector('.evidence-status').textContent=a.evidence?.kind==='box'?'你的证据框：'+JSON.stringify(a.evidence.box):a.evidence?.kind==='entire_focus'?'已明确选择：整个蓝框为观察范围':'尚未设置证据位置';const needed=['supports','refutes'].includes(a.label);for(const b of card.querySelectorAll('.evidence-actions button'))b.disabled=!needed;}
 $('drawing-hint').textContent=active?'正在为第'+(cfg.schema.claims.findIndex(c=>c.id===active)+1)+'句画证据框：在蓝框内拖动；画错可清除重画。':'点击某一句的“画证据框”，再在蓝框内拖动。';
}
function drawCards(){
 $('claims').replaceChildren();for(const [index,c] of cfg.schema.claims.entries()){
  const card=document.createElement('article');card.className='claim';card.id='claim-'+c.id;
  const title=document.createElement('p');title.className='claim-title';title.textContent=(index+1)+'. '+c.zh;card.appendChild(title);
  const help=document.createElement('p');help.className='claim-help';help.textContent=c.help;card.appendChild(help);
  const choices=document.createElement('div');choices.className='choices';for(const [v,label] of Object.entries(cfg.schema.labels)){
   const l=document.createElement('label'),r=document.createElement('input');r.type='radio';r.name=c.id;r.value=v;r.checked=payload.answers[c.id].label===v;r.addEventListener('change',()=>{payload.answers[c.id].label=v;if(!['supports','refutes'].includes(v)){payload.answers[c.id].evidence=null;if(active===c.id)active=null}changed();stash();redraw()});l.append(r,document.createTextNode(label));choices.appendChild(l);
  }card.appendChild(choices);
  const actions=document.createElement('div');actions.className='evidence-actions';for(const [name,fn] of [
   ['画证据框',()=>{active=c.id;redraw();$('canvas').scrollIntoView({block:'center',behavior:'smooth'})}],
   ['整个蓝框就是观察范围',()=>{payload.answers[c.id].evidence={kind:'entire_focus'};changed();stash();redraw()}],
   ['清除证据框',()=>{payload.answers[c.id].evidence=null;changed();stash();redraw()}]]){const b=document.createElement('button');b.textContent=name;b.onclick=fn;actions.appendChild(b)}card.appendChild(actions);
  const status=document.createElement('p');status.className='evidence-status';card.appendChild(status);
  const comment=document.createElement('textarea');comment.rows=1;comment.placeholder='可留空；若句子不合适，请写一句你的建议';comment.setAttribute('aria-label','第'+(index+1)+'句说明');comment.value=payload.answers[c.id].comment;comment.oninput=()=>{payload.answers[c.id].comment=comment.value;changed();stash()};card.appendChild(comment);$('claims').appendChild(card);
 }redraw();
}
function view(){const r=cfg.cases[cursor],b=bounds();$('canvas').setAttribute('viewBox',zoomed?`${b[0]} ${b[1]} ${b[2]-b[0]} ${b[3]-b[1]}`:`0 0 ${r.width} ${r.height}`);$('zoom').textContent=zoomed?'已放大局部':'局部放大'}
function progress(){const n=Object.keys(latest).length;$('progress').textContent=`已保存 ${n} / ${cfg.total_tasks} 例（40不同区域＋4复核）`;$('pilot-note').hidden=!cfg.cases.slice(0,12).every(r=>latest[r.case_id]);for(const option of $('jump').options){const r=cfg.cases[Number(option.value)];option.textContent=`第${r.index}例${latest[r.case_id]?' ✓':''}`}}
function load(i){stash();cursor=i;const r=cfg.cases[cursor],saved=latest[r.case_id];payload=saved?structuredClone(saved.payload):blank();dirty=false;active=null;saveId=null;zoomed=false;
 const draft=localStorage.getItem(key());if(draft){try{const d=JSON.parse(draft);if(d.base_revision===(saved?.revision||0)){payload=d.payload;dirty=true;say('已恢复本机未保存草稿，请核对后点保存。')}else{say('此例有旧草稿，服务器记录已更新。旧草稿保留，请先核对。',true)}}catch{say('本机草稿无法读取，未覆盖服务器记录。',true)}}
 $('case-title').textContent=`第${r.index} / ${cfg.total_tasks}例 · ${r.filename}`;$('photo').setAttribute('href','/image/'+r.source_id);$('photo').setAttribute('width',r.width);$('photo').setAttribute('height',r.height);$('note').value=payload.note||'';for(const radio of document.querySelectorAll('input[name=presence]'))radio.checked=payload.target_presence===radio.value;$('jump').value=String(cursor);$('previous').disabled=cursor===0;$('next').disabled=cursor===cfg.cases.length-1;$('saved-state').textContent=dirty?'有未保存草稿':saved?`服务器已保存，第${saved.revision}版`:'尚未作答，所有选项均需你确认';drawCards();view();progress();localStorage.setItem('localEvidenceCursor:'+cfg.source_binding_sha256+':'+who,String(cursor));}
function point(event){const p=new DOMPoint(event.clientX,event.clientY).matrixTransform($('canvas').getScreenCTM().inverse()),b=bounds();return [Math.max(b[0],Math.min(b[2],p.x)),Math.max(b[1],Math.min(b[3],p.y))]}
$('canvas').onpointerdown=e=>{if(!active||e.button!==0)return;const raw=new DOMPoint(e.clientX,e.clientY).matrixTransform($('canvas').getScreenCTM().inverse()),b=bounds();if(raw.x<b[0]||raw.x>b[2]||raw.y<b[1]||raw.y>b[3]){say('请在蓝框内起笔；可先点“局部放大”。',true);return}drawStart=point(e);$('canvas').setPointerCapture(e.pointerId);$('draft').removeAttribute('hidden');for(const [k,v] of Object.entries({x:drawStart[0],y:drawStart[1],width:0,height:0}))$('draft').setAttribute(k,v)};
$('canvas').onpointermove=e=>{if(!drawStart)return;const p=point(e),b=[Math.min(drawStart[0],p[0]),Math.min(drawStart[1],p[1]),Math.abs(p[0]-drawStart[0]),Math.abs(p[1]-drawStart[1])];for(const [k,v] of ['x','y','width','height'].map((k,i)=>[k,b[i]]))$('draft').setAttribute(k,v)};
$('canvas').onpointerup=e=>{if(!drawStart)return;const p=point(e),b=[Math.min(drawStart[0],p[0]),Math.min(drawStart[1],p[1]),Math.max(drawStart[0],p[0]),Math.max(drawStart[1],p[1])].map(v=>Math.round(v*100)/100);drawStart=null;$('draft').setAttribute('hidden','');if(b[2]-b[0]<3||b[3]-b[1]<3){say('框太小，请重画，或选择整个蓝框为观察范围。',true);return}payload.answers[active].evidence={kind:'box',box:b};changed();stash();redraw()};
$('canvas').onpointercancel=()=>{drawStart=null;$('draft').setAttribute('hidden','')};
for(const radio of document.querySelectorAll('input[name=presence]'))radio.onchange=()=>{payload.target_presence=radio.value;changed();stash()};
$('note').oninput=()=>{payload.note=$('note').value;changed();stash()};$('zoom').onclick=()=>{zoomed=true;view()};$('reset-view').onclick=()=>{zoomed=false;view()};
$('previous').onclick=()=>load(Math.max(0,cursor-1));$('next').onclick=()=>load(Math.min(cfg.cases.length-1,cursor+1));$('jump').onchange=()=>load(Number($('jump').value));
$('save').onclick=async()=>{const r=cfg.cases[cursor];$('save').disabled=true;try{saveId??=crypto.randomUUID();const request={case_id:r.case_id,annotator:who,schema_version:cfg.schema.version,expected_revision:latest[r.case_id]?.revision||0,request_id:saveId,payload};const q=await fetch('/api/save',{method:'POST',headers:{'Content-Type':'application/json','X-Local-Annotation-Token':cfg.token},body:JSON.stringify(request)});const z=await q.json();if(!q.ok)throw Error(z.error||q.status);latest[r.case_id]={payload:structuredClone(payload),revision:z.revision,timestamp:z.timestamp};dirty=false;localStorage.removeItem(key());say(`第${r.index}例已保存，第${z.revision}版。`);progress();if(cursor<cfg.cases.length-1)load(cursor+1);else{$('saved-state').textContent='最后一例已保存；可下载记录。训练仍需人工核对与新协议。'}}catch(e){say(e.message,true);stash()}finally{$('save').disabled=false}};
async function switchUser(){if(dirty)stash();const nextWho=$('annotator').value.trim();const s=await get('/api/state?annotator='+encodeURIComponent(nextWho));dirty=false;who=nextWho;latest=s.latest;localStorage.setItem('localEvidenceAnnotator',who);load(Math.min(cfg.cases.length-1,Number(localStorage.getItem('localEvidenceCursor:'+cfg.source_binding_sha256+':'+who)||0)));say('已载入此代号的记录。')}
$('switch-user').onclick=()=>switchUser().catch(e=>say(e.message,true));$('export').onclick=()=>{const a=document.createElement('a');a.href='/api/export?annotator='+encodeURIComponent(who);a.download='local-evidence.json';a.click()};
addEventListener('beforeunload',e=>{if(dirty){stash();e.preventDefault();e.returnValue=''}});
document.addEventListener('keydown',e=>{if(e.ctrlKey&&e.key==='Enter'){e.preventDefault();$('save').click()}});
async function init(){cfg=await get('/api/config');$('qa').hidden=!cfg.test_mode;$('jump').innerHTML=cfg.cases.map((r,i)=>`<option value="${i}">第${r.index}例</option>`).join('');$('annotator').value=localStorage.getItem('localEvidenceAnnotator')||'annotator_1';await switchUser()}
init().catch(e=>say('页面载入失败：'+e.message,true));
