"use strict";
const names={A_basic:"A 基础指令",B_knowledge:"B 极光知识",C_unrelated_length_control:"C 等长度无关文字"},NS="http://www.w3.org/2000/svg",$=id=>document.getElementById(id);
let data,subset=[],index=0,selectedCases=new Set;
function node(tag,attrs={},text){const el=document.createElementNS(NS,tag);for(const [k,v] of Object.entries(attrs))el.setAttribute(k,v);if(text!==undefined)el.textContent=text;return el;}
function panel(r,arm){
 const div=document.createElement("section");div.className="panel";const title=document.createElement("h3");title.textContent=arm?names[arm]:"用户确认框";div.append(title);
 const svg=node("svg",{viewBox:"0 0 440 440",role:"img","aria-label":title.textContent});svg.append(node("image",{href:"../data/images/"+r.id+".jpg",width:440,height:440}));
 const boxes=arm?r.models[arm].boxes:r.gt;
 boxes.forEach((b,i)=>{svg.append(node("rect",{x:b[0],y:b[1],width:b[2]-b[0],height:b[3]-b[1],fill:"none",stroke:arm?"#ffd556":"#45edbe","stroke-width":2,"vector-effect":"non-scaling-stroke"}));svg.append(node("text",{x:b[0]+3,y:Math.max(12,b[1]-4),fill:"#fff",stroke:"#17322e","stroke-width":.5,"font-size":12},String(i+1)));});
 div.append(svg);const counts=document.createElement("div");counts.className="counts";
 if(arm){const m=r.models[arm].metrics;counts.textContent="TP "+m.tp+" · FP "+m.fp+" · FN "+m.fn+(m.format_valid?"":" · 格式异常");}
 else counts.textContent=r.gt.length+" 个确认目标";div.append(counts);
 if(arm){const raw=document.createElement("div");raw.className="raw";raw.textContent=r.models[arm].raw_output;div.append(raw);}return div;
}
function draw(){
 $("panels").replaceChildren();if(!subset.length){$("filename").textContent="当前筛选无图片";$("position").textContent="0 / 0";return;}
 const r=subset[index];$("filename").textContent=r.filename;$("position").textContent=(index+1)+" / "+subset.length;$("prev").disabled=index===0;$("next").disabled=index===subset.length-1;
 $("panels").append(panel(r,null),...data.arms.map(a=>panel(r,a)));
}
function filter(){
 const f=$("filter").value,q=$("search").value.toLowerCase();
 subset=data.records.filter(r=>{
 if(q&&!r.filename.toLowerCase().includes(q))return false;
 const a=r.models.A_basic.metrics,b=r.models.B_knowledge.metrics;
 return f==="all"||f==="preselected"&&selectedCases.has(r.id)||f==="A_error"&&(a.fp||a.fn)||f==="B_error"&&(b.fp||b.fn)||f==="B_recovered"&&b.tp>a.tp||f==="B_worse"&&b.fn>a.fn||f==="negative"&&!r.gt.length;
 });index=0;draw();
}
$("filter").onchange=filter;$("search").oninput=filter;$("prev").onclick=()=>{index--;draw();};$("next").onclick=()=>{index++;draw();};
(async()=>{
 const [d,s,v]=await Promise.all([fetch("../results/gallery_data.json").then(r=>r.json()),fetch("../results/summary.json").then(r=>r.json()),fetch("visual_cases.json").then(r=>r.json())]);
 data=d;selectedCases=new Set(v.records.map(r=>r.id));
 for(const a of data.arms){
 const x=s.primary[a],card=document.createElement("div");card.className="card";const title=document.createElement("strong");title.textContent=names[a];
 const n=document.createElement("div");n.className="big";n.textContent="F1 "+(x.f1*100).toFixed(2)+"%";
 const detail=document.createElement("div");detail.className="muted";detail.textContent="TP "+x.tp+" · FP "+x.fp+" · FN "+x.fn+" · 无目标图FP/图 "+x.negative_FP_per_image.toFixed(2);
 card.append(title,n,detail);$("summary").append(card);
 }
 const x=s.decision;$("decision").textContent="知识组相对基础组 "+(x.delta_B_A*100).toFixed(2)+" 个百分点；相对等长度无关文字 "+(x.delta_B_C*100).toFixed(2)+" 个百分点。固定探索门槛："+(x.screen_promising?"达到":"未达到")+"。本轮不自动追加训练。";
 filter();
})().catch(e=>{$("filename").textContent="结果尚未就绪："+e.message;});
