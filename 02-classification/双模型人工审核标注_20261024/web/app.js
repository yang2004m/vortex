"use strict";
const $=id=>document.getElementById(id), NS="http://www.w3.org/2000/svg";
const statusNames={unreviewed:"未审核",accepted:"已保存框",negative_confirmed:"确认无目标",skipped:"已跳过"};
let boot, listing={items:[],ids:[],matched:0,page:1}, current=null, currentId=null, boxes=[], selected=-1;
let chosen="manual", mode="draw", dirty=false, history=[], future=[], zoom=1, gesture=null, loading=false, saving=false;
let draftTimer, toastTimer, searchTimer, loadGeneration=0, exportTimer, listSequence=0;
const clone=x=>JSON.parse(JSON.stringify(x));
const coords=b=>({x1:b.x1,y1:b.y1,x2:b.x2,y2:b.y2});
function toast(t){$("toast").textContent=t;$("toast").hidden=false;clearTimeout(toastTimer);toastTimer=setTimeout(()=>$("toast").hidden=true,5000);}
async function api(path,body){
 const options=body===undefined?{}:{method:"POST",headers:{"Content-Type":"application/json","X-Review-Token":boot.token},body:JSON.stringify(body)};
 const r=await fetch(path,options),data=await r.json();
 if(!r.ok)throw new Error(data.error||"请求失败");return data;
}
function updateCounts(c){$("stats").textContent="已审核 "+c.reviewed+" / "+c.total+" · 已保存 "+c.boxes+" 个框";}
function draftKey(){return "aurora.review."+boot.project_id+"."+currentId;}
function settingKey(){return "aurora.settings."+boot.project_id;}
function remember(){try{localStorage.setItem(settingKey(),JSON.stringify({last:currentId,filter:$("filter").value,search:$("search").value,autoNext:$("autoNext").checked}));}catch(e){}}
function snapshot(){return {boxes:clone(boxes),chosen,note:$("note").value};}
function pushUndo(){history.push(snapshot());if(history.length>80)history.shift();future=[];}
function restore(s){boxes=clone(s.boxes);chosen=s.chosen;$("note").value=s.note;selected=-1;markDirty();render();}
function undo(){if(!history.length||saving)return;future.push(snapshot());restore(history.pop());}
function redo(){if(!future.length||saving)return;history.push(snapshot());restore(future.pop());}
function persistDraft(){
 if(!current||!dirty)return;
 try{localStorage.setItem(draftKey(),JSON.stringify({...snapshot(),base_revision:current.annotation?.revision||0,updated:Date.now()}));$("draftState").textContent="修改已暂存本机；点击保存后才进入训练数据";}
 catch(e){$("draftState").textContent="浏览器草稿空间不足，请及时点击保存";}
}
function markDirty(){dirty=true;$("saveState").textContent="有修改，尚未保存";clearTimeout(draftTimer);draftTimer=setTimeout(persistDraft,150);}
function make(tag,attrs={},text){const n=document.createElementNS(NS,tag);for(const [k,v] of Object.entries(attrs))n.setAttribute(k,v);if(text!==undefined)n.textContent=text;return n;}
function renderSvg(svg,bs,editable){
 svg.replaceChildren();if(!currentId)return;
 svg.append(make("image",{href:"/original/"+currentId,x:0,y:0,width:440,height:440,preserveAspectRatio:"none"}));
 bs.forEach((b,i)=>{
  const s=editable&&i===selected;
  svg.append(make("rect",{x:b.x1,y:b.y1,width:b.x2-b.x1,height:b.y2-b.y1,class:"svg-box"+(s?" selected":""),"data-box":i}));
  svg.append(make("text",{x:Math.min(423,b.x1+3),y:Math.max(13,b.y1-4),class:"svg-number","pointer-events":"none"},String(i+1)));
  if(s){
   const points={nw:[b.x1,b.y1],n:[(b.x1+b.x2)/2,b.y1],ne:[b.x2,b.y1],e:[b.x2,(b.y1+b.y2)/2],se:[b.x2,b.y2],s:[(b.x1+b.x2)/2,b.y2],sw:[b.x1,b.y2],w:[b.x1,(b.y1+b.y2)/2]};
   const hs=7/Math.max(.6,zoom);
   for(const [name,[x,y]] of Object.entries(points))svg.append(make("rect",{x:x-hs/2,y:y-hs/2,width:hs,height:hs,class:"handle","data-box":i,"data-handle":name,style:"cursor:"+name+"-resize"}));
  }
 });
}
function render(){
 if(!current)return;
 renderSvg($("editSvg"),boxes,true);
 $("boxCount").textContent=boxes.length+" 个框";
 $("originText").textContent=chosen==="qwen"?"以 Qwen 框为起点，可继续修改":chosen==="detector"?"以专用模型框为起点，可继续修改":"手工标注";
 $("qwenCard").classList.toggle("chosen",chosen==="qwen");
 $("detectorCard").classList.toggle("chosen",chosen==="detector");
 $("drawBtn").classList.toggle("active",mode==="draw");$("selectBtn").classList.toggle("active",mode==="select");
 $("editSvg").style.cursor=mode==="draw"?"crosshair":"default";
 $("undoBtn").disabled=!history.length||saving;$("redoBtn").disabled=!future.length||saving;$("deleteBtn").disabled=selected<0||saving;
 $("boxList").replaceChildren();
 if(!boxes.length){const d=document.createElement("p");d.className="muted";d.textContent="尚无框。选择一个模型，或在左侧图上拖动画框。";$("boxList").append(d);}
 boxes.forEach((b,i)=>{
  const btn=document.createElement("button");btn.className="box-row"+(i===selected?" selected":"");
  const a=document.createElement("span");a.textContent="框 "+(i+1);
  const v=document.createElement("span");v.textContent=(b.x2-b.x1).toFixed(1)+" × "+(b.y2-b.y1).toFixed(1);
  btn.append(a,v);btn.onclick=()=>{selected=i;setMode("select");};$("boxList").append(btn);
 });
 $("coordFields").hidden=selected<0||!boxes[selected];
 if(boxes[selected])for(const k of ["x1","y1","x2","y2"])$(k).value=Number(boxes[selected][k].toFixed(4));
}
function setMode(m){mode=m;render();}
function setZoom(value){
 zoom=Math.min(4,Math.max(.5,value));
 const vp=$("canvasViewport"),fit=Math.min(vp.clientWidth,vp.clientHeight)-24;
 const size=Math.max(220,fit)*zoom;$("canvasStage").style.width=size+"px";$("canvasStage").style.height=size+"px";
 $("zoomLabel").textContent=Math.round(zoom*100)+"%";if(current)render();
}
async function loadList(page=listing.page||1){
 const seq=++listSequence;
 const x=await api("/api/list?filter="+encodeURIComponent($("filter").value)+"&search="+encodeURIComponent($("search").value)+"&page="+page);
 if(seq!==listSequence)return;
 listing=x;updateCounts(x.counts);
 $("listSummary").textContent=x.matched+" 张符合当前筛选";
 $("pageText").textContent=x.page+" / "+Math.max(1,Math.ceil(x.matched/60));
 $("pagePrev").disabled=x.page<=1;$("pageNext").disabled=x.page*60>=x.matched;
 $("imageList").replaceChildren();
 for(const r of x.items){
  const btn=document.createElement("button");btn.className="queue-item"+(r.id===currentId?" current":"");
  const name=document.createElement("div");name.className="queue-name";name.textContent=r.filename;
  const info=document.createElement("div");info.className="queue-info";
  const s=document.createElement("span");s.className="status-"+r.status;s.textContent=statusNames[r.status];
  const count=document.createElement("span");count.textContent="Q "+r.qwen+" · 专 "+r.detector;
  info.append(s,count);btn.append(name,info);btn.onclick=()=>openCase(r.id);$("imageList").append(btn);
 }
}
function savedLinks(a){
 $("savedLinks").replaceChildren();if(!a)return;
 const text=document.createElement("span");text.textContent="已保存第 "+a.revision+" 版 · "+statusNames[a.status]+"　";$("savedLinks").append(text);
 for(const [label,name] of [["坐标 JSON","annotation.json"],["带框预览","preview.jpg"],["YOLO 标签","label.txt"]]){
  if(a.status==="skipped"&&name!=="annotation.json")continue;
  const ael=document.createElement("a");ael.textContent=label;ael.href="/api/artifact/"+a.image_id+"/"+a.revision+"/"+name+"?download=1";
  ael.style.marginRight="12px";$("savedLinks").append(ael);
 }
}
async function openCase(id){
 if(saving||!id)return;persistDraft();const gen=++loadGeneration;loading=true;
 try{
  const d=await api("/api/case/"+id);if(gen!==loadGeneration)return;
  current=d;currentId=id;remember();boxes=(d.annotation?.boxes||[]).map(coords);chosen=d.annotation?.chosen_source||"manual";
  selected=-1;history=[];future=[];dirty=false;gesture=null;mode="draw";$("note").value=d.annotation?.note||"";
  $("filename").textContent=d.case.filename;
  $("caseMeta").textContent="原图 440 × 440 · 日期 "+(d.case.dates.join("、")||"未知")+" · "+(d.annotation?statusNames[d.annotation.status]:"未审核");
  const msgs=[];
  if(d.case.folder_label_conflict)msgs.push("此图在原目录中存在图级标签冲突，请根据图像本身审核。");
  if(d.case.human_review)msgs.push("此图另有历史人工记录（"+(d.case.human_review.status||"未知")+"），当前审核独立保存。");
  $("warning").hidden=!msgs.length;$("warning").textContent=msgs.join(" ");
  for(const m of ["qwen","detector"]){
   const p=d.case.models[m];renderSvg($(m+"Svg"),p.boxes,false);
   $(m+"Count").textContent=p.boxes.length+" 个框";
   $(m+"Status").textContent=p.result_status==="invalid_output"?"原回答格式异常，无可用框":p.boxes.length?"点击采用后可继续修改":"未输出框；请人工检查是否存在目标";
   $(m==="qwen"?"useQwen":"useDetector").disabled=!p.boxes.length;
  }
  $("saveState").textContent=d.annotation?"已保存 · 第 "+d.annotation.revision+" 版":"尚未保存";
  $("draftState").textContent="草稿自动留在本机浏览器";
  try{
   const draft=JSON.parse(localStorage.getItem(draftKey())||"null");
   if(draft&&draft.base_revision===(d.annotation?.revision||0)&&Array.isArray(draft.boxes)){
    boxes=draft.boxes;chosen=draft.chosen;$("note").value=draft.note||"";dirty=true;
    $("saveState").textContent="已恢复未保存草稿";$("draftState").textContent="恢复了本机草稿，请检查后保存";
   }
  }catch(e){}
  $("history").textContent=d.history.length?"已保留 "+d.history.length+" 个修订版本":"保存后将保留修订历史";
  savedLinks(d.annotation);render();setZoom(1);
  document.querySelectorAll(".queue-item").forEach((el,i)=>el.classList.toggle("current",listing.items[i]?.id===id));
  updateNav();
 }catch(e){toast(e.message);}finally{if(gen===loadGeneration)loading=false;}
}
function updateNav(){
 const idx=listing.ids.indexOf(currentId);
 $("prevBtn").disabled=saving||idx<=0;$("nextBtn").disabled=saving||idx<0||idx>=listing.ids.length-1;
}
function navigate(delta){if(saving)return;persistDraft();const i=listing.ids.indexOf(currentId);if(i>=0)openCase(listing.ids[i+delta]);}
function adopt(m){
 if(!current||saving)return;pushUndo();boxes=current.case.models[m].boxes.map(coords);chosen=m;selected=-1;setMode("select");markDirty();
 toast("已采用"+(m==="qwen"?" Qwen ":"专用模型")+"框，可补画或调整后保存");
}
function startManual(){if(!current||saving)return;pushUndo();boxes=[];chosen="manual";selected=-1;markDirty();setMode("draw");$("editSvg").scrollIntoView({behavior:"smooth",block:"center"});}
function deleteSelected(){if(selected<0||saving)return;pushUndo();boxes.splice(selected,1);selected=-1;markDirty();render();}
function pt(ev){
 const p=$("editSvg").createSVGPoint();p.x=ev.clientX;p.y=ev.clientY;
 const q=p.matrixTransform($("editSvg").getScreenCTM().inverse());
 return {x:Math.max(0,Math.min(440,q.x)),y:Math.max(0,Math.min(440,q.y))};
}
$("editSvg").addEventListener("pointerdown",ev=>{
 if(!current||loading||saving||ev.button!==0)return;
 ev.preventDefault();const p=pt(ev),boxAttr=ev.target.getAttribute("data-box"),handle=ev.target.getAttribute("data-handle"),i=boxAttr===null?-1:Number(boxAttr);
 if(handle||(mode==="select"&&i>=0)){
  selected=i;gesture={kind:handle?"resize":"move",handle,start:p,original:clone(boxes[i]),before:snapshot(),changed:false};render();
 }else if(mode==="draw"){
  gesture={kind:"draw",start:p,before:snapshot(),changed:false};selected=boxes.length;boxes.push({x1:p.x,y1:p.y,x2:p.x,y2:p.y});render();
 }else{selected=-1;render();return;}
 $("editSvg").setPointerCapture(ev.pointerId);
});
$("editSvg").addEventListener("pointermove",ev=>{
 if(!gesture)return;const p=pt(ev),g=gesture;let b=boxes[selected];if(!b)return;
 if(g.kind==="draw"){
  b.x1=Math.min(g.start.x,p.x);b.y1=Math.min(g.start.y,p.y);b.x2=Math.max(g.start.x,p.x);b.y2=Math.max(g.start.y,p.y);
 }else if(g.kind==="move"){
  const o=g.original,dx=Math.max(-o.x1,Math.min(440-o.x2,p.x-g.start.x)),dy=Math.max(-o.y1,Math.min(440-o.y2,p.y-g.start.y));
  Object.assign(b,{x1:o.x1+dx,x2:o.x2+dx,y1:o.y1+dy,y2:o.y2+dy});
 }else{
  const o=g.original;Object.assign(b,o);
  if(g.handle.includes("w"))b.x1=Math.min(o.x2-.1,p.x);
  if(g.handle.includes("e"))b.x2=Math.max(o.x1+.1,p.x);
  if(g.handle.includes("n"))b.y1=Math.min(o.y2-.1,p.y);
  if(g.handle.includes("s"))b.y2=Math.max(o.y1+.1,p.y);
 }
 g.changed=true;render();
});
function endGesture(ev){
 if(!gesture)return;const g=gesture;gesture=null;
 try{$("editSvg").releasePointerCapture(ev.pointerId);}catch(e){}
 if(g.kind==="draw"&&(boxes[selected].x2-boxes[selected].x1<1||boxes[selected].y2-boxes[selected].y1<1)){
  boxes=g.before.boxes;selected=-1;render();return;
 }
 if(g.changed){history.push(g.before);future=[];markDirty();}render();
}
$("editSvg").addEventListener("pointerup",endGesture);
$("editSvg").addEventListener("pointercancel",ev=>{
 if(!gesture)return;const g=gesture;gesture=null;boxes=g.before.boxes;selected=-1;render();
});
function setSaving(value){
 saving=value;
 for(const id of ["saveBtn","skipBtn","negativeBtn","manualBtn","clearBtn","applyCoords"])$(id).disabled=value;
 for(const m of ["qwen","detector"])$(m==="qwen"?"useQwen":"useDetector").disabled=value||!current?.case.models[m].boxes.length;
 $("saveBtn").textContent=value?"保存中…":"保存标注";updateNav();render();
}
async function save(status){
 if(!current||saving)return;
 if(status==="accepted"&&!boxes.length)return toast("请先选择模型框或手动画框。无目标图片请点击“确认整图无目标”。");
 persistDraft();
 const id=currentId,next=listing.ids[listing.ids.indexOf(id)+1],savedDraftKey=draftKey();
 const payload={request_id:crypto.randomUUID(),base_revision:current.annotation?.revision||0,status,chosen_source:chosen,boxes:status==="accepted"?clone(boxes):[],note:$("note").value,full_image_confirmed:status!=="skipped"};
 setSaving(true);
 try{
  const result=await api("/api/save/"+id,payload);
  localStorage.removeItem(savedDraftKey);dirty=false;clearTimeout(draftTimer);
  current.annotation=result.annotation;boxes=result.annotation.boxes.map(coords);
  $("saveState").textContent="已保存 · 第 "+result.annotation.revision+" 版";
  $("draftState").textContent="已写入磁盘，关闭页面后仍保留";savedLinks(result.annotation);updateCounts(result.counts);
  toast(status==="skipped"?"已记录跳过，不会进入训练数据":status==="negative_confirmed"?"已保存为人工确认的无目标图":"框、坐标和干净原图已保存");
  await loadList();
  setSaving(false);
  if($("autoNext").checked&&next)await openCase(next);else await openCase(id);
 }catch(e){setSaving(false);persistDraft();toast(e.message+"；当前修改仍保留为草稿");}
}
$("useQwen").onclick=()=>adopt("qwen");$("useDetector").onclick=()=>adopt("detector");
$("manualBtn").onclick=startManual;$("drawBtn").onclick=()=>setMode("draw");$("selectBtn").onclick=()=>setMode("select");
$("undoBtn").onclick=undo;$("redoBtn").onclick=redo;$("deleteBtn").onclick=deleteSelected;
$("clearBtn").onclick=()=>{if(!current||saving)return;pushUndo();boxes=[];selected=-1;markDirty();render();};
$("applyCoords").onclick=()=>{
 if(selected<0)return;const b=Object.fromEntries(["x1","y1","x2","y2"].map(k=>[k,Number($(k).value)]));
 if(!Object.values(b).every(Number.isFinite)||!(0<=b.x1&&b.x1<b.x2&&b.x2<=440&&0<=b.y1&&b.y1<b.y2&&b.y2<=440))return toast("请输入原图范围内的有效框坐标");
 pushUndo();boxes[selected]=b;markDirty();render();
};
$("note").addEventListener("input",()=>{if(current)markDirty();});
$("zoomIn").onclick=()=>setZoom(zoom*1.25);$("zoomOut").onclick=()=>setZoom(zoom/1.25);$("zoomFit").onclick=()=>setZoom(1);
$("saveBtn").onclick=()=>save("accepted");$("skipBtn").onclick=()=>save("skipped");
$("negativeBtn").onclick=()=>{if(current)$("negativeDialog").showModal();};
$("cancelNegative").onclick=()=>$("negativeDialog").close();
$("confirmNegative").onclick=()=>{$("negativeDialog").close();save("negative_confirmed");};
$("prevBtn").onclick=()=>navigate(-1);$("nextBtn").onclick=()=>navigate(1);
$("pagePrev").onclick=()=>loadList(listing.page-1).catch(e=>toast(e.message));
$("pageNext").onclick=()=>loadList(listing.page+1).catch(e=>toast(e.message));
$("refreshBtn").onclick=()=>loadList().catch(e=>toast(e.message));
$("filter").onchange=()=>{remember();loadList(1).catch(e=>toast(e.message));};
$("autoNext").onchange=remember;
$("search").oninput=()=>{clearTimeout(searchTimer);searchTimer=setTimeout(()=>{remember();loadList(1).catch(e=>toast(e.message));},250);};
window.addEventListener("resize",()=>setZoom(zoom));
window.addEventListener("beforeunload",()=>persistDraft());
document.addEventListener("keydown",ev=>{
 if(ev.target.matches("input,textarea,select")||$("negativeDialog").open||$("exportDialog").open)return;
 if((ev.ctrlKey||ev.metaKey)&&ev.key.toLowerCase()==="s"){ev.preventDefault();save("accepted");}
 else if((ev.ctrlKey||ev.metaKey)&&ev.key.toLowerCase()==="z"){ev.preventDefault();ev.shiftKey?redo():undo();}
 else if((ev.ctrlKey||ev.metaKey)&&ev.key.toLowerCase()==="y"){ev.preventDefault();redo();}
 else if(ev.key==="Delete"||ev.key==="Backspace"){ev.preventDefault();deleteSelected();}
 else if(ev.key.toLowerCase()==="d")setMode("draw");
 else if(ev.key.toLowerCase()==="v")setMode("select");
 else if(ev.key==="Escape"){selected=-1;render();}
});
async function pollExport(id){
 try{
  const j=await api("/api/export/"+id);
  $("exportProgress").max=j.total||1;$("exportProgress").value=j.completed||0;
  $("exportState").textContent=j.status==="running"?"正在导出 "+j.completed+" / "+j.total+" 张…":j.status==="complete"?"导出完成："+j.images+" 张图片，"+j.boxes+" 个框。":"导出失败："+j.error;
  if(j.status==="running"){exportTimer=setTimeout(()=>pollExport(id),1000);return;}
  $("exportBtn").disabled=false;
  if(j.status==="complete"){
   const link=document.createElement("a");link.href=j.download_url;link.textContent="下载完整训练数据 ZIP";
   const dir=document.createElement("p");dir.textContent="文件已保存到："+j.directory;
   $("exportLinks").replaceChildren(link,dir);
  }
 }catch(e){$("exportState").textContent=e.message;$("exportBtn").disabled=false;}
}
$("exportBtn").onclick=async()=>{
 $("exportDialog").showModal();$("exportState").textContent="正在准备当前已保存标注的快照…";$("exportLinks").replaceChildren();
 $("exportProgress").value=0;$("exportBtn").disabled=true;
 try{const j=await api("/api/export",{});pollExport(j.id);}
 catch(e){$("exportState").textContent=e.message;$("exportBtn").disabled=false;}
};
$("closeExport").onclick=()=>$("exportDialog").close();
(async()=>{
 try{
  boot=await api("/api/bootstrap");updateCounts(boot.counts);
  $("testBanner").hidden=!boot.test_mode;$("storagePath").textContent="保存位置："+boot.storage+" · 原预测与旧标注保留，当前审核独立记录";
  let settings={};try{settings=JSON.parse(localStorage.getItem(settingKey())||"{}");}catch(e){}
  if(settings.filter)$("filter").value=settings.filter;if(settings.search)$("search").value=settings.search;
  if(typeof settings.autoNext==="boolean")$("autoNext").checked=settings.autoNext;
  await loadList(1);
  if(settings.last&&listing.ids.includes(settings.last)){const page=Math.floor(listing.ids.indexOf(settings.last)/60)+1;if(page!==1)await loadList(page);await openCase(settings.last);}
  else if(listing.items.length)await openCase(listing.items[0].id);
 }catch(e){$("filename").textContent="未能载入";toast(e.message);}
})();
