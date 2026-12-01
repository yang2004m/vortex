from pathlib import Path
p=Path(__file__).resolve().parents[1]
f=p/"web/app.js";s=f.read_text(encoding="utf-8-sig")
s=s.replace('function draftKey(){return "aurora.review."+boot.project_id+"."+currentId;}','function draftKey(){return "aurora.review."+boot.project_id+"."+currentId;}\nfunction settingKey(){return "aurora.settings."+boot.project_id;}\nfunction remember(){try{localStorage.setItem(settingKey(),JSON.stringify({last:currentId,filter:$("filter").value,search:$("search").value,autoNext:$("autoNext").checked}));}catch(e){}}')
s=s.replace('current=d;currentId=id;boxes=', 'current=d;currentId=id;remember();boxes=')
s=s.replace('$("filter").onchange=()=>loadList(1).catch(e=>toast(e.message));', '$("filter").onchange=()=>{remember();loadList(1).catch(e=>toast(e.message));};\n$("autoNext").onchange=remember;')
s=s.replace('searchTimer=setTimeout(()=>loadList(1).catch(e=>toast(e.message)),250);','searchTimer=setTimeout(()=>{remember();loadList(1).catch(e=>toast(e.message));},250);')
s=s.replace('await loadList(1);if(listing.items.length)await openCase(listing.items[0].id);','let settings={};try{settings=JSON.parse(localStorage.getItem(settingKey())||"{}");}catch(e){}\n  if(settings.filter)$("filter").value=settings.filter;if(settings.search)$("search").value=settings.search;\n  if(typeof settings.autoNext==="boolean")$("autoNext").checked=settings.autoNext;\n  await loadList(1);\n  if(settings.last&&listing.ids.includes(settings.last)){const page=Math.floor(listing.ids.indexOf(settings.last)/60)+1;if(page!==1)await loadList(page);await openCase(settings.last);}\n  else if(listing.items.length)await openCase(listing.items[0].id);')
f.write_text(s,encoding="utf-8")
f=p/"code/store.py";s=f.read_text(encoding="utf-8-sig")
s=s.replace('reqsha=hashlib.sha256(json.dumps(payload,','reqsha=hashlib.sha256((i+json.dumps(payload,')
s=s.replace('allow_nan=False).encode("utf-8")).hexdigest()','allow_nan=False)).encode("utf-8")).hexdigest()')
f.write_text(s,encoding="utf-8")
