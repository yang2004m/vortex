"""Local, revisioned human annotations. Source predictions are read-only."""
from __future__ import annotations
import csv, hashlib, io, json, math, os, shutil, sqlite3, threading, uuid, zipfile
from datetime import datetime, timezone
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
def utc(): return datetime.now(timezone.utc).isoformat()
def digest(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()
def read_json(p): return json.loads(Path(p).read_text(encoding="utf-8-sig"))
def write_json(p,obj):
    Path(p).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
def clean_boxes(raw,w,h):
    if not isinstance(raw,list) or len(raw)>100: raise ValueError("框列表无效，最多100个框")
    boxes=[]
    for b in raw:
        if not isinstance(b,dict): raise ValueError("框格式无效")
        vals=[]
        for k in ("x1","y1","x2","y2"):
            v=b.get(k)
            if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v):
                raise ValueError("框坐标必须是有限数值")
            vals.append(float(v))
        x1,y1,x2,y2=vals
        if not (0<=x1<x2<=w and 0<=y1<y2<=h): raise ValueError("框必须在原图范围内且宽高大于0")
        boxes.append(dict(zip(("x1","y1","x2","y2"),vals)))
    return boxes
class Conflict(Exception): pass

class Store:
    def __init__(self,storage=None):
        self.config=read_json(ROOT/"project.json")
        idx=ROOT/"data/source_index.json"
        if digest(idx)!=self.config["source_index_sha256"]: raise RuntimeError("Source index hash mismatch")
        self.records=read_json(idx)["records"]
        self.byid={r["id"]:r for r in self.records}
        self.storage=Path(storage or self.config["storage"]).resolve()
        if not self.storage.is_relative_to(ROOT): raise RuntimeError("Storage must be inside application directory")
        self.storage.mkdir(parents=True,exist_ok=True)
        for d in ("originals","items","exports"): (self.storage/d).mkdir(exist_ok=True)
        self.db=self.storage/"annotations.sqlite3"
        self.lock=threading.RLock()
        self.export_lock=threading.Lock()
        self.export_jobs={}
        self.original_verified=set()
        self.prediction_verified=set()
        with self.connect() as c:
            c.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS revisions(
             image_id TEXT NOT NULL, revision INTEGER NOT NULL, request_id TEXT NOT NULL UNIQUE,
             created_utc TEXT NOT NULL, status TEXT NOT NULL, relative_dir TEXT NOT NULL,
             annotation_json TEXT NOT NULL, request_sha256 TEXT NOT NULL,
             PRIMARY KEY(image_id,revision));
            CREATE TABLE IF NOT EXISTS current(image_id TEXT PRIMARY KEY,revision INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
            """)
            identity=c.execute("SELECT value FROM metadata WHERE key='project_id'").fetchone()
            if identity and identity[0]!=self.config["project_id"]: raise RuntimeError("Storage belongs to another project")
            c.execute("INSERT OR IGNORE INTO metadata VALUES('project_id',?)",(self.config["project_id"],))
    def connect(self):
        c=sqlite3.connect(self.db,timeout=30); c.row_factory=sqlite3.Row
        c.execute("PRAGMA synchronous=FULL")
        return c
    def record(self,i):
        if i not in self.byid: raise KeyError("图片不存在")
        return self.byid[i]
    def original(self,i):
        r=self.record(i); p=Path(r["path"])
        if i not in self.original_verified:
            if digest(p)!=r["sha256"]: raise RuntimeError("原图SHA不一致")
            with Image.open(p) as im:
                if im.size!=(r["width"],r["height"]): raise RuntimeError("原图尺寸不一致")
            self.original_verified.add(i)
        return p
    def verify_predictions(self,i):
        for m,v in self.record(i)["models"].items():
            if (i,m) not in self.prediction_verified:
                if digest(v["path"])!=v["sha256"]: raise RuntimeError("模型结果SHA不一致")
                self.prediction_verified.add((i,m))
    def current(self,i):
        self.record(i)
        with self.connect() as c:
            a=c.execute("SELECT r.annotation_json FROM revisions r JOIN current t ON r.image_id=t.image_id AND r.revision=t.revision WHERE r.image_id=?",(i,)).fetchone()
        return json.loads(a[0]) if a else None
    def history(self,i):
        self.record(i)
        with self.connect() as c:
            rows=c.execute("SELECT revision,created_utc,status FROM revisions WHERE image_id=? ORDER BY revision DESC",(i,)).fetchall()
        return [dict(r) for r in rows]
    def get_revision(self,i,rev):
        self.record(i)
        with self.connect() as c:
            a=c.execute("SELECT annotation_json FROM revisions WHERE image_id=? AND revision=?",(i,rev)).fetchone()
        if not a: raise KeyError("版本不存在")
        return json.loads(a[0])
    def counts(self):
        v={"total":len(self.records),"accepted":0,"negative_confirmed":0,"skipped":0,"boxes":0}
        with self.connect() as c:
            rows=c.execute("SELECT annotation_json FROM revisions r JOIN current t ON r.image_id=t.image_id AND r.revision=t.revision").fetchall()
        for r in rows:
            a=json.loads(r[0]); v[a["status"]]+=1; v["boxes"]+=len(a["boxes"]) if a["status"]=="accepted" else 0
        v["reviewed"]=v["accepted"]+v["negative_confirmed"]+v["skipped"]
        v["unreviewed"]=v["total"]-v["reviewed"]
        return v
    def list_images(self,filter="all",search="",page=1,limit=60):
        with self.connect() as c:
            statuses={r["image_id"]:r["status"] for r in c.execute("SELECT r.image_id,r.status FROM revisions r JOIN current t ON r.image_id=t.image_id AND r.revision=t.revision")}
        result=[]; search=search.casefold().strip()
        for r in self.records:
            status=statuses.get(r["id"],"unreviewed")
            if search and search not in (r["filename"]+" "+r["id"]).casefold(): continue
            if filter in ("unreviewed","accepted","negative_confirmed","skipped") and status!=filter: continue
            if filter=="different" and len(r["models"]["qwen"]["boxes"])==len(r["models"]["detector"]["boxes"]): continue
            if filter=="conflict" and not r["folder_label_conflict"]: continue
            result.append({"id":r["id"],"filename":r["filename"],"status":status,
             "qwen":len(r["models"]["qwen"]["boxes"]),"detector":len(r["models"]["detector"]["boxes"])})
        page=max(1,int(page));limit=min(200,max(1,int(limit)))
        return {"items":result[(page-1)*limit:page*limit],"matched":len(result),"page":page,"counts":self.counts(),"ids":[r["id"] for r in result]}
    def case(self,i):
        r=self.record(i); self.verify_predictions(i)
        return {"case":r,"annotation":self.current(i),"history":self.history(i)}
    def _copy_clean(self,i):
        r=self.record(i); dest=self.storage/"originals"/(i+".jpg")
        if dest.exists():
            if digest(dest)!=r["sha256"]: raise RuntimeError("保存的原图SHA不一致")
        else:
            src=self.original(i); tmp=dest.with_name(dest.name+"."+uuid.uuid4().hex+".tmp")
            shutil.copyfile(src,tmp)
            if digest(tmp)!=r["sha256"]: raise RuntimeError("原图复制校验失败")
            os.replace(tmp,dest)
        return dest
    def _render(self,src,dest,boxes):
        with Image.open(src) as im:
            im=im.convert("RGB"); draw=ImageDraw.Draw(im)
            for n,b in enumerate(boxes,1):
                draw.rectangle([b[k] for k in ("x1","y1","x2","y2")],outline=(255,210,40),width=2)
                x,y=b["x1"],max(0,b["y1"]-14)
                draw.rectangle((x,y,x+30,y+14),fill=(255,210,40)); draw.text((x+2,y),str(n),fill=(0,0,0))
            im.save(dest,quality=95,subsampling=0)
    def save(self,i,payload):
        r=self.record(i)
        req=payload.get("request_id")
        try: uuid.UUID(req)
        except (ValueError,TypeError,AttributeError): raise ValueError("保存请求编号无效")
        raw_base=payload.get("base_revision",0)
        if isinstance(raw_base,bool) or not isinstance(raw_base,int) or raw_base<0: raise ValueError("版本号无效")
        status=payload.get("status")
        if status not in ("accepted","negative_confirmed","skipped"): raise ValueError("审核状态无效")
        boxes=clean_boxes(payload.get("boxes",[]),r["width"],r["height"])
        if status=="accepted" and not boxes: raise ValueError("没有框。请手动画框，或明确确认整图无目标")
        if status!="accepted" and boxes: raise ValueError("无目标或跳过不能包含训练框")
        if status=="negative_confirmed" and payload.get("full_image_confirmed") is not True: raise ValueError("请明确确认整图无目标")
        if status=="accepted" and payload.get("full_image_confirmed") is not True: raise ValueError("请确认已检查整图目标")
        chosen=payload.get("chosen_source","manual")
        if chosen not in ("qwen","detector","manual"): raise ValueError("框来源无效")
        note=payload.get("note","")
        if not isinstance(note,str) or len(note)>4000: raise ValueError("备注最多4000字")
        reqsha=hashlib.sha256((i+json.dumps(payload,sort_keys=True,ensure_ascii=False,allow_nan=False)).encode("utf-8")).hexdigest()
        with self.lock, self.connect() as c:
            c.execute("BEGIN IMMEDIATE")
            previous=c.execute("SELECT annotation_json,request_sha256 FROM revisions WHERE request_id=?",(req,)).fetchone()
            if previous:
                if previous["request_sha256"]!=reqsha: raise Conflict("同一保存编号包含不同内容")
                return json.loads(previous["annotation_json"])
            row=c.execute("SELECT revision FROM current WHERE image_id=?",(i,)).fetchone()
            revision=row[0] if row else 0
            if revision!=raw_base: raise Conflict("此图已在其他页面保存，请重新载入后再修改")
            self.verify_predictions(i)
            modelboxes=clean_boxes(r["models"][chosen]["boxes"],r["width"],r["height"]) if chosen in r["models"] else None
            exact=modelboxes==boxes if modelboxes is not None else False
            origin="human_selected_model" if exact and status=="accepted" else ("human_modified_model" if chosen!="manual" and status=="accepted" else "human_drawn")
            if status!="accepted": origin="human_confirmed_negative" if status=="negative_confirmed" else "human_skipped"
            rev=revision+1; rel=Path("items")/i/("r%04d_%s"%(rev,uuid.uuid4().hex[:10]))
            folder=self.storage/rel; folder.mkdir(parents=True)
            a={"schema":"aurora_human_annotation_v1","project_id":self.config["project_id"],"image_id":i,"revision":rev,
             "created_utc":utc(),"status":status,"class_name":self.config["class_name"],
             "filename":r["filename"],"image_sha256":r["sha256"],"width":r["width"],"height":r["height"],
             "coordinate_system":"original continuous pixel xyxy; origin top-left; no +1 area",
             "boxes":[dict(b,class_id=0) for b in boxes],"full_image_reviewed":status!="skipped",
             "chosen_source":chosen,"annotation_origin":origin,"note":note,
             "source_predictions":{m:{"sha256":v["sha256"],"checkpoint_sha256":v["checkpoint_sha256"],"source_fold":v["source_fold"],"boxes":v["boxes"]} for m,v in r["models"].items()},
             "dates":r["dates"],"source_fold":r["source_fold"],"fold_policy":r["fold_policy"],
             "legacy39_id":r["legacy39_id"],"previous_human_review":r["human_review"],
             "folder_label_conflict":r["folder_label_conflict"],"source_aliases":r["aliases"],
             "artifact_directory":rel.as_posix(),"optimizer_updates":0,"training_eligible":status in ("accepted","negative_confirmed")}
            if status!="skipped":
                src=self._copy_clean(i)
                self._render(src,folder/"preview.jpg",boxes)
                lines=[]
                for b in boxes:
                    x1,y1,x2,y2=(b[k] for k in ("x1","y1","x2","y2"))
                    lines.append("0 %.12f %.12f %.12f %.12f"%((x1+x2)/(2*r["width"]),(y1+y2)/(2*r["height"]),(x2-x1)/r["width"],(y2-y1)/r["height"]))
                (folder/"label.txt").write_text("\n".join(lines)+("\n" if lines else ""),encoding="utf-8")
                a["clean_image_path"]=str(src)
                a["preview_sha256"]=digest(folder/"preview.jpg")
                a["yolo_sha256"]=digest(folder/"label.txt")
            write_json(folder/"annotation.json",a)
            c.execute("INSERT INTO revisions VALUES(?,?,?,?,?,?,?,?)",(i,rev,req,a["created_utc"],status,rel.as_posix(),json.dumps(a,ensure_ascii=False,allow_nan=False),reqsha))
            c.execute("INSERT INTO current VALUES(?,?) ON CONFLICT(image_id) DO UPDATE SET revision=excluded.revision",(i,rev))
            c.commit()
            return a
    def artifact(self,i,rev,name):
        if name not in ("annotation.json","preview.jpg","label.txt"): raise KeyError("文件不存在")
        a=self.get_revision(i,rev); p=self.storage/a["artifact_directory"]/name
        if not p.is_file(): raise KeyError("文件不存在")
        return p
    def start_export(self):
        with self.export_lock:
            if any(j["status"]=="running" for j in self.export_jobs.values()): raise Conflict("已有导出正在进行")
            with self.connect() as c:
                snap=[json.loads(r[0]) for r in c.execute("SELECT annotation_json FROM revisions r JOIN current t ON r.image_id=t.image_id AND r.revision=t.revision WHERE r.status IN ('accepted','negative_confirmed') ORDER BY r.image_id")]
            if not snap: raise ValueError("尚无已确认标注，请先保存至少一张")
            required=sum(self.original(a["image_id"]).stat().st_size for a in snap)*3+100*1024*1024
            if shutil.disk_usage(self.storage).free<required: raise ValueError("磁盘空间不足，请保留更多空间后导出")
            jobid=datetime.now().strftime("%Y%m%d_%H%M%S")+"_"+uuid.uuid4().hex[:8]
            self.export_jobs[jobid]={"id":jobid,"status":"running","completed":0,"total":len(snap),"created_utc":utc()}
            threading.Thread(target=self._export,args=(jobid,snap),daemon=True).start()
            return dict(self.export_jobs[jobid])
    def _export(self,jobid,snap):
        job=self.export_jobs[jobid]; folder=self.storage/"exports"/jobid
        try:
            folder.mkdir()
            for d in ("images","labels","previews"): (folder/d).mkdir()
            imgs=[]; anns=[]; boxes=[]; metadata=[]; aliasrows=[]
            for n,a in enumerate(snap,1):
                i=a["image_id"]; r=self.record(i); src=self._copy_clean(i)
                shutil.copyfile(src,folder/"images"/(i+".jpg"))
                if digest(folder/"images"/(i+".jpg"))!=a["image_sha256"]: raise RuntimeError("导出原图SHA错误")
                old=self.storage/a["artifact_directory"]
                if digest(old/"preview.jpg")!=a["preview_sha256"] or digest(old/"label.txt")!=a["yolo_sha256"]: raise RuntimeError("标注预览或标签SHA不一致")
                shutil.copyfile(old/"label.txt",folder/"labels"/(i+".txt"))
                shutil.copyfile(old/"preview.jpg",folder/"previews"/(i+".jpg"))
                imgs.append({"id":n,"file_name":i+".jpg","width":a["width"],"height":a["height"],"source_image_id":i})
                for k,b in enumerate(a["boxes"],1):
                    x1,y1,x2,y2=(b[z] for z in ("x1","y1","x2","y2"))
                    anns.append({"id":len(anns)+1,"image_id":n,"category_id":1,"bbox":[x1,y1,x2-x1,y2-y1],"area":(x2-x1)*(y2-y1),"iscrowd":0})
                    boxes.append({"image_id":i,"filename":a["filename"],"revision":a["revision"],"box_number":k,"class_id":0,**{z:b[z] for z in ("x1","y1","x2","y2")},"origin":a["annotation_origin"]})
                metadata.append({"image_id":i,"filename":a["filename"],"revision":a["revision"],"status":a["status"],"box_count":len(a["boxes"]),"dates":";".join(a["dates"]),"legacy39_id":a["legacy39_id"] or "","source_fold":a["source_fold"],"fold_policy":a["fold_policy"],"folder_label_conflict":a["folder_label_conflict"],"chosen_source":a["chosen_source"],"image_sha256":a["image_sha256"]})
                for alias in r["aliases"]: aliasrows.append({"image_id":i,**alias})
                job["completed"]=n
            write_json(folder/"annotations.json",{"schema":"aurora_human_dataset_v1","created_utc":utc(),"project_id":self.config["project_id"],"images":snap,"split":"unassigned; group by date/event before training; do not treat legacy development images as new blind test"})
            write_json(folder/"annotations_coco.json",{"info":{"description":"Human-reviewed auroral vortex boxes; unassigned split"},"images":imgs,"annotations":anns,"categories":[{"id":1,"name":"auroral_vortex"}]})
            def csvwrite(name,rows,fields):
                with (folder/name).open("w",newline="",encoding="utf-8-sig") as f:
                    w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
            csvwrite("boxes.csv",boxes,["image_id","filename","revision","box_number","class_id","x1","y1","x2","y2","origin"])
            csvwrite("images.csv",metadata,["image_id","filename","revision","status","box_count","dates","legacy39_id","source_fold","fold_policy","folder_label_conflict","chosen_source","image_sha256"])
            csvwrite("source_aliases.csv",aliasrows,["image_id","path","relative_path","folder_label","bytes"])
            (folder/"classes.txt").write_text("auroral_vortex\n",encoding="utf-8")
            (folder/"使用说明.txt").write_text("images 是未绘框原图，labels 是YOLO格式（class 0），annotations_coco.json 使用category 1。\npreviews 仅供人工观察，不应用作训练输入。\n只导出人工保存的目标框或明确确认无目标的图片；未审核与跳过图不进入数据集。\n本快照没有随机分配训练/验证集。后续请按日期/事件分组，避免重复图和历史开发集泄漏。\n历史图原来的划分/标注/F1不因本次审核被覆盖。这里的框是用户审核记录，不代表新的独立测试。\n",encoding="utf-8")
            files=[{"path":p.relative_to(folder).as_posix(),"bytes":p.stat().st_size,"sha256":digest(p)} for p in sorted(folder.rglob("*")) if p.is_file()]
            write_json(folder/"manifest.json",{"project_id":self.config["project_id"],"export_id":jobid,"images":len(snap),"boxes":len(boxes),"source_index_sha256":self.config["source_index_sha256"],"revisions":[{"image_id":a["image_id"],"revision":a["revision"]} for a in snap],"files":files})
            zpath=self.storage/"exports"/(jobid+".zip")
            with zipfile.ZipFile(zpath,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
                for p in folder.rglob("*"):
                    if p.is_file(): z.write(p,p.relative_to(folder).as_posix())
            job.update(status="complete",directory=str(folder),zip_path=str(zpath),sha256=digest(zpath),images=len(snap),boxes=len(boxes),completed_utc=utc(),download_url="/api/export/"+jobid+"/download")
            write_json(self.storage/"exports"/(jobid+".receipt.json"),job)
        except Exception as e:
            job.update(status="failed",error=str(e),failed_utc=utc())
            write_json(self.storage/"exports"/(jobid+".failure.json"),job)
    def export_status(self,jobid):
        if jobid in self.export_jobs: return dict(self.export_jobs[jobid])
        if not all(c.isalnum() or c=="_" for c in jobid): raise KeyError("导出不存在")
        p=self.storage/"exports"/(jobid+".receipt.json")
        if not p.exists(): raise KeyError("导出不存在")
        return read_json(p)
