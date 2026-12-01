"""Standalone training-image localization gallery; Python standard library only.

``write_gallery`` writes only ``output_dir/index.html`` (atomically).  The caller
owns image inference and the six-panel JPEGs.  No image or model is loaded here.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path, PurePosixPath
import tempfile
from urllib.parse import quote


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _panel_url(value):
    """Keep image links inside this gallery, including when opened via file://."""
    value = str(value).replace("\\", "/")
    path = PurePosixPath(value)
    if (not value or path.is_absolute() or ":" in value or ".." in path.parts
            or not path.parts or path.parts[0] != "cases"):
        raise ValueError("panel_path must be a relative path inside cases/")
    return quote(path.as_posix(), safe="/-._~")


def _script_json(value):
    # Escape HTML script terminators and JavaScript line separators.  Dynamic
    # strings are subsequently inserted only with textContent, never innerHTML.
    return (json.dumps(value, ensure_ascii=False, allow_nan=False)
            .replace("&", "\\u0026").replace("<", "\\u003c")
            .replace(">", "\\u003e").replace("\u2028", "\\u2028")
            .replace("\u2029", "\\u2029"))


def write_gallery(output_dir, records, metadata):
    """Write a portable gallery and return the absolute ``index.html`` Path.

    ``metadata['completed']`` is the number of completed image records, not a
    boolean.  It defaults to ``len(records)`` and must agree with that count.
    A complete badge additionally requires ``metadata['status'] == 'complete'``;
    a full running snapshot is still awaiting the caller's final validation.
    ``metadata['total']`` defaults to 4380.  Images may still be in progress;
    neither image existence nor GPU state is inspected by this function.
    """
    rows = []
    seen_ids, seen_indices = set(), set()
    for source in records:
        row = dict(source)
        for key in ("index", "id", "relative_path", "label", "pred_cls", "p_vortex", "box_count", "panel_path"):
            if key not in row:
                raise ValueError(f"Missing record field: {key}")
        row["index"] = _integer(row["index"], "record.index")
        row["id"] = str(row["id"])
        row["relative_path"] = str(row["relative_path"])
        if not row["id"] or row["id"] in seen_ids or row["index"] in seen_indices:
            raise ValueError("Record ids and indices must be nonempty and unique")
        seen_ids.add(row["id"])
        seen_indices.add(row["index"])
        for key in ("label", "pred_cls"):
            if isinstance(row[key], bool) or row[key] not in (0, 1):
                raise ValueError(f"{key} must be 0 or 1")
            row[key] = int(row[key])
        if isinstance(row["p_vortex"], bool):
            raise ValueError("p_vortex must be a finite probability in [0, 1]")
        row["p_vortex"] = float(row["p_vortex"])
        if not math.isfinite(row["p_vortex"]) or not 0 <= row["p_vortex"] <= 1:
            raise ValueError("p_vortex must be a finite probability in [0, 1]")
        row["box_count"] = _integer(row["box_count"], "record.box_count")
        row["panel_path"] = str(row["panel_path"])
        row["panel_url"] = _panel_url(row["panel_path"])
        rows.append({key: row[key] for key in (
            "index", "id", "relative_path", "label", "pred_cls", "p_vortex", "box_count", "panel_path", "panel_url")})
    rows.sort(key=lambda row: row["index"])
    meta = dict(metadata)
    meta["total"] = _integer(meta.get("total", 4380), "metadata.total", 1)
    meta["completed"] = _integer(meta.get("completed", len(rows)), "metadata.completed")
    if meta["completed"] != len(rows) or meta["completed"] > meta["total"]:
        raise ValueError("metadata.completed must equal len(records) and not exceed total")
    if meta.get("has_box_annotations", False) is not False:
        raise ValueError("This gallery is for training images without box annotations")
    meta["has_box_annotations"] = False
    meta["threshold"] = float(meta.get("threshold", 0.2))
    if not math.isfinite(meta["threshold"]) or not 0 <= meta["threshold"] <= 1:
        raise ValueError("metadata.threshold must be finite in [0, 1]")
    document = _HTML.replace("__RECORDS_JSON__", _script_json(rows)).replace("__METADATA_JSON__", _script_json(meta))
    destination = Path(output_dir).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / "index.html"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", prefix=".index.",
                                         suffix=".tmp", dir=destination, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(document)
        os.replace(temporary, target)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return target


_HTML = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>训练集定位可视化 · 固定涡旋类</title>
<style>
:root{color-scheme:light;--ink:#1b2635;--muted:#566274;--line:#dce2e8;--blue:#185d91;--bg:#f4f6f9}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 system-ui,-apple-system,"Segoe UI","Microsoft YaHei",sans-serif}
header,main{width:min(1800px,96%);margin:auto}header{padding:26px 0 16px}h1{font-size:27px;line-height:1.3;margin:0 0 10px}p{margin:8px 0}.muted{color:var(--muted)}
.status{display:inline-block;border:1px solid #9fbad0;background:#eef6fc;color:#164e77;border-radius:7px;padding:5px 12px;font-weight:650}.status.complete{background:#edf7ef;border-color:#a8c9af;color:#245d33}.status.failed{background:#fff1eb;border-color:#e5bdad;color:#973723}
#modelLine{overflow-wrap:anywhere;font-size:13px}.notice{padding:14px 18px;background:white;border:1px solid var(--line);border-left:4px solid var(--blue);border-radius:7px}
.notice strong{font-weight:650}.notice p{margin:3px 0}.filters{display:flex;align-items:end;gap:12px;flex-wrap:wrap;margin:18px 0 10px;padding:16px;background:white;border:1px solid var(--line);border-radius:8px}
label{display:flex;flex-direction:column;gap:5px;font-size:13px;font-weight:600}select,input,button{font:inherit;color:var(--ink);border:1px solid #aeb8c5;border-radius:5px;background:white;padding:8px 10px;min-height:40px}
input{width:min(330px,70vw)}select{cursor:pointer}button{cursor:pointer}button:hover:not(:disabled){background:#edf4fa}button:disabled{color:#9aa1ad;cursor:default}button:focus-visible,a:focus-visible,input:focus-visible,select:focus-visible{outline:3px solid #83b8e0;outline-offset:2px}
.summary{display:flex;justify-content:space-between;gap:12px;align-items:center;flex-wrap:wrap;padding:3px 0 10px}.pager{display:flex;align-items:center;gap:10px;flex-wrap:wrap}.pageText{min-width:85px;text-align:center;font-variant-numeric:tabular-nums}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}.card{min-width:0;background:white;border:1px solid var(--line);border-radius:8px;overflow:hidden}.imageLink{display:block;background:#e7ebef}.imageLink img{display:block;width:100%;height:auto;min-height:95px;object-fit:contain}.cardBody{padding:11px 14px 13px}.filename{font-size:13px;font-weight:650;overflow-wrap:anywhere;margin:0 0 6px}.details{font-size:13px;display:flex;gap:5px 16px;flex-wrap:wrap;font-variant-numeric:tabular-nums}.badge{display:inline-block;border-radius:4px;padding:0 6px;border:1px solid #bac9d5}.badge.correct{color:#245d33;background:#edf7ef;border-color:#b6d2bc}.badge.incorrect{color:#973723;background:#fff1eb;border-color:#e5bdad}.hint{font-size:12px;color:var(--muted);margin-top:7px}.empty{grid-column:1/-1;text-align:center;background:white;border:1px dashed #b8c3d0;border-radius:8px;padding:45px 10px}footer{padding:22px 0 30px;color:var(--muted);font-size:13px}
@media(min-width:1500px){.grid{grid-template-columns:repeat(3,minmax(0,1fr))}}@media(max-width:850px){.grid{grid-template-columns:1fr}h1{font-size:23px}.filters{gap:10px}.notice{font-size:13px}}
</style>
</head>
<body>
<header>
<h1>训练集定位可视化</h1>
<div id="status" class="status" role="status"></div>
<p id="modelLine" class="muted"></p>
<div class="notice">
<p><strong>这是训练集上的定性查看：</strong>所有图片均生成固定涡旋类 <strong>1</strong> 的定位图，<strong>不按分类预测门控</strong>；非涡旋图也会显示该类别的响应与预测框。</p>
<p>每张图每种 map 独立 min–max 归一化至 <strong>0–1</strong>，颜色表示相对激活强度，<strong>不是定位概率</strong>，不同图片或 map 的颜色强弱不能直接比较。</p>
<p><strong>没有真值定位框，因此没有定位 F1，也不能据此判断框的定位正确率。</strong>下方“真值”仅指图片的<strong>分类标签</strong>；“预测正确”也仅评价分类。</p>
<p id="panelGuide"></p>
</div>
</header>
<main>
<noscript><p class="notice">请在浏览器中启用 JavaScript 以显示本地图片列表；此页面无需联网。</p></noscript>
<form id="filters" class="filters" autocomplete="off">
<label>分类真值<select id="labelFilter"><option value="all">全部类别</option><option value="0">0 · 非涡旋</option><option value="1">1 · 涡旋</option></select></label>
<label>分类预测<select id="predictionFilter"><option value="all">全部预测</option><option value="0">预测 0 · 非涡旋</option><option value="1">预测 1 · 涡旋</option></select></label>
<label>分类正确性<select id="correctnessFilter"><option value="all">全部</option><option value="correct">预测正确</option><option value="incorrect">预测错误</option></select></label>
<label>文件名或路径<input id="search" type="search" placeholder="输入文件名或路径片段" aria-label="按文件名或路径筛选"></label>
<label>每页图片数<select id="pageSize"><option value="24">24 张</option><option value="48">48 张</option></select></label>
<button id="reset" type="button">重置筛选</button>
</form>
<div class="summary"><div id="resultCount" aria-live="polite"></div><nav class="pager" aria-label="顶部翻页"><button id="previous" type="button">上一页</button><span id="pageText" class="pageText"></span><button id="next" type="button">下一页</button></nav></div>
<div id="grid" class="grid" aria-label="训练图片六面板预览"></div>
<div class="summary" style="margin-top:16px"><span class="muted">点击预览可在新标签页打开完整六面板图片。</span><nav class="pager" aria-label="底部翻页"><button id="previousBottom" type="button">上一页</button><span id="pageTextBottom" class="pageText"></span><button id="nextBottom" type="button">下一页</button></nav></div>
<footer>浏览页内含筛选数据；图片从相邻 cases/ 文件夹读取。移动或分享时请保留 index.html 与 cases/ 的相对位置。运行中页面是已完成结果的快照，刷新后可查看最新生成版本。</footer>
</main>
<script type="application/json" id="recordsData">__RECORDS_JSON__</script>
<script type="application/json" id="metadataData">__METADATA_JSON__</script>
<script>
"use strict";
(() => {
const records=JSON.parse(document.getElementById("recordsData").textContent);
const meta=JSON.parse(document.getElementById("metadataData").textContent);
const byId=id=>document.getElementById(id);
const show=value=>value===undefined||value===null?"未记录":typeof value==="object"?JSON.stringify(value):String(value);
const status=byId("status"),done=meta.completed===meta.total&&meta.status==="complete",failed=meta.status==="failed";
const state=failed?"失败":done?"完整":meta.completed===meta.total?"校验中":"运行中";
status.textContent=state+"：已完成 "+meta.completed.toLocaleString()+" / "+meta.total.toLocaleString()+" 张训练图片";
status.classList.toggle("complete",done);
status.classList.toggle("failed",failed);
byId("modelLine").textContent="模型："+show(meta.model)+" · seed："+show(meta.seed)+" · epoch："+show(meta.epoch);
byId("panelGuide").textContent="六面板：原图 / PSA / SAF / 融合响应（PSA × SAF）/ 二值图 / 预测框。二值化阈值 t="+meta.threshold+"；每张卡片的框数指 M3 融合图的预测框数量。";
const controls=["labelFilter","predictionFilter","correctnessFilter","search","pageSize"];
let page=1,filtered=[];
function node(tag,text,className){const item=document.createElement(tag);if(text!==undefined)item.textContent=text;if(className)item.className=className;return item;}
function card(row){
 const article=node("article",undefined,"card");
 const link=node("a",undefined,"imageLink");link.href=row.panel_url;link.target="_blank";link.rel="noopener";
 link.setAttribute("aria-label","打开完整六面板："+row.relative_path);
 const image=document.createElement("img");image.src=row.panel_url;image.alt="训练图 "+row.relative_path+"：原图、PSA、SAF、融合响应、二值图、预测框";image.loading="lazy";image.decoding="async";
 link.appendChild(image);article.appendChild(link);
 const body=node("div",undefined,"cardBody");body.appendChild(node("p","#"+row.index+" · "+row.relative_path,"filename"));
 const details=node("div",undefined,"details");
 details.appendChild(node("span","分类真值："+row.label+"（"+(row.label===1?"涡旋":"非涡旋")+"）"));
 details.appendChild(node("span","预测："+row.pred_cls+"（"+(row.pred_cls===1?"涡旋":"非涡旋")+"）"));
 const correct=row.label===row.pred_cls;details.appendChild(node("span",correct?"分类正确":"分类错误","badge "+(correct?"correct":"incorrect")));
 details.appendChild(node("span","分类 P(涡旋)："+row.p_vortex.toFixed(4)));
 details.appendChild(node("span","M3 预测框："+row.box_count));body.appendChild(details);
 body.appendChild(node("div","固定类别 1 · 未门控 · 无真值定位框 · 点击查看完整图片","hint"));article.appendChild(body);return article;
}
function render(){
 const label=byId("labelFilter").value,pred=byId("predictionFilter").value,correctness=byId("correctnessFilter").value;
 const query=byId("search").value.trim().toLocaleLowerCase();
 filtered=records.filter(row=>(label==="all"||row.label===Number(label))&&(pred==="all"||row.pred_cls===Number(pred))&&(correctness==="all"||(row.label===row.pred_cls)===(correctness==="correct"))&&(!query||row.relative_path.toLocaleLowerCase().includes(query)));
 const size=Number(byId("pageSize").value),pages=Math.max(1,Math.ceil(filtered.length/size));page=Math.max(1,Math.min(page,pages));
 const start=(page-1)*size,end=Math.min(start+size,filtered.length),grid=byId("grid");grid.replaceChildren();
 if(!filtered.length)grid.appendChild(node("div",records.length?"没有符合筛选条件的图片。":"尚无已完成的图片；推理进行后刷新页面查看。","empty"));
 else{const fragment=document.createDocumentFragment();for(const row of filtered.slice(start,end))fragment.appendChild(card(row));grid.appendChild(fragment);}
 byId("resultCount").textContent="匹配 "+filtered.length.toLocaleString()+" / 已完成 "+records.length.toLocaleString()+" 张"+(filtered.length?" · 当前显示 "+(start+1)+"–"+end:"");
 for(const id of ["pageText","pageTextBottom"])byId(id).textContent="第 "+page+" / "+pages+" 页";
 for(const id of ["previous","previousBottom"])byId(id).disabled=page===1;
 for(const id of ["next","nextBottom"])byId(id).disabled=page===pages;
}
function turn(delta){page+=delta;render();byId("filters").scrollIntoView({block:"start"});}
for(const id of controls)byId(id).addEventListener(id==="search"?"input":"change",()=>{page=1;render();});
for(const id of ["previous","previousBottom"])byId(id).addEventListener("click",()=>turn(-1));
for(const id of ["next","nextBottom"])byId(id).addEventListener("click",()=>turn(1));
byId("filters").addEventListener("submit",event=>event.preventDefault());
byId("reset").addEventListener("click",()=>{HTMLFormElement.prototype.reset.call(byId("filters"));page=1;render();});
render();
})();
</script>
</body>
</html>
'''
