"""Loopback annotation app. User revisions are append-only SQLite rows."""
import argparse
import datetime
import hashlib
import http.server
import json
import math
import pathlib
import re
import secrets
import sqlite3
import urllib.parse

ROOT=pathlib.Path(__file__).resolve().parents[1]
LABELS={'supports','refutes','unclear','wording_issue'}


def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()


class Store:
    def __init__(self,state):
        self.state=pathlib.Path(state);self.state.mkdir(parents=True,exist_ok=True);self.db=self.state/'annotations.sqlite3'
        with self.connect() as c:
            c.executescript('''CREATE TABLE IF NOT EXISTS revisions(
                seq INTEGER PRIMARY KEY AUTOINCREMENT, case_id TEXT NOT NULL, annotator TEXT NOT NULL,
                revision INTEGER NOT NULL, request_id TEXT UNIQUE NOT NULL, payload TEXT NOT NULL,
                timestamp TEXT NOT NULL, UNIQUE(case_id,annotator,revision));''')
    def connect(self):
        c=sqlite3.connect(self.db,timeout=10);c.row_factory=sqlite3.Row
        c.execute('PRAGMA journal_mode=WAL');c.execute('PRAGMA synchronous=FULL');return c
    def latest(self,annotator):
        with self.connect() as c:
            rows=c.execute('SELECT a.* FROM revisions a JOIN (SELECT case_id,MAX(revision) r FROM revisions WHERE annotator=? GROUP BY case_id) b ON a.case_id=b.case_id AND a.revision=b.r WHERE a.annotator=?',(annotator,annotator)).fetchall()
        return {r['case_id']:dict(payload=json.loads(r['payload']),revision=r['revision'],timestamp=r['timestamp']) for r in rows}
    def save(self,case,annotator,payload,expected,request_id):
        encoded=json.dumps(payload,ensure_ascii=False,sort_keys=True,allow_nan=False)
        with self.connect() as c:
            c.execute('BEGIN IMMEDIATE')
            old=c.execute('SELECT * FROM revisions WHERE request_id=?',(request_id,)).fetchone()
            if old:
                if (old['case_id'],old['annotator'],old['payload'])!=(case,annotator,encoded):raise ValueError('保存编号重复且内容不同，请刷新后重试。')
                return dict(revision=old['revision'],timestamp=old['timestamp'],idempotent=True)
            current=c.execute('SELECT COALESCE(MAX(revision),0) n FROM revisions WHERE case_id=? AND annotator=?',(case,annotator)).fetchone()['n']
            if current!=expected:raise RuntimeError('这一例已在另一页面更新。请刷新后核对，旧记录仍保留。')
            stamp=now();c.execute('INSERT INTO revisions(case_id,annotator,revision,request_id,payload,timestamp) VALUES(?,?,?,?,?,?)',(case,annotator,current+1,request_id,encoded,stamp))
        return dict(revision=current+1,timestamp=stamp,idempotent=False)
    def all_rows(self,annotator):
        with self.connect() as c:return [dict(r) for r in c.execute('SELECT * FROM revisions WHERE annotator=? ORDER BY seq',(annotator,))]


def annotator(value):
    if not isinstance(value,str) or not re.fullmatch(r'[\w\u4e00-\u9fff.-]{1,40}',value):raise ValueError('标注者代号请用1—40个字母、数字、汉字、点或短横线。')
    return value


def validate(data,cases,schema):
    if not isinstance(data,dict):raise ValueError('数据格式错误。')
    case=cases.get(data.get('case_id'))
    if case is None:raise ValueError('病例不存在。')
    annotator(data.get('annotator'))
    if data.get('schema_version')!=schema['version']:raise ValueError('描述版本已变化，请重新载入。')
    if not isinstance(data.get('expected_revision'),int) or data['expected_revision']<0:raise ValueError('保存版本错误。')
    if not isinstance(data.get('request_id'),str) or not re.fullmatch(r'[A-Za-z0-9-]{16,80}',data['request_id']):raise ValueError('保存编号错误。')
    p=data.get('payload')
    if not isinstance(p,dict) or p.get('target_presence') not in ['present','absent','uncertain']:raise ValueError('请先确认蓝框内有无你要找的目标，允许不确定。')
    answers=p.get('answers');ids={x['id'] for x in schema['claims']}
    if not isinstance(answers,dict) or set(answers)!=ids:raise ValueError('三句描述都需要明确选择。')
    if not isinstance(p.get('note',''),str) or len(p.get('note',''))>3000:raise ValueError('备注过长。')
    f=case['focus_box']
    for id_,a in answers.items():
        if not isinstance(a,dict) or a.get('label') not in LABELS:raise ValueError('请选择每一句的判断。')
        if not isinstance(a.get('comment',''),str) or len(a.get('comment',''))>1000:raise ValueError('说明过长。')
        ev=a.get('evidence')
        if a['label'] in ['supports','refutes']:
            if not isinstance(ev,dict) or ev.get('kind') not in ['box','entire_focus']:raise ValueError('支持/反驳需要证据框，或明确选用整个蓝框。')
            if ev['kind']=='box':
                b=ev.get('box')
                if not isinstance(b,list) or len(b)!=4 or any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in b):raise ValueError('证据框坐标错误。')
                if not (f[0]-.01<=b[0]<b[2]<=f[2]+.01 and f[1]-.01<=b[1]<b[3]<=f[3]+.01 and b[2]-b[0]>=3 and b[3]-b[1]>=3):raise ValueError('请在蓝框内画至少3像素宽高的证据框。')
            elif set(ev)!={'kind'}:raise ValueError('整体观察无需额外坐标。')
        elif ev is not None:raise ValueError('不确定或措辞问题不应附带确定的证据框。')
        if a['label']=='wording_issue' and not a.get('comment','').strip():raise ValueError('请简短说明这句话哪里不合适，或写你的建议。')
    return case,p


def run(root,state,port,test_mode=False):
    global ROOT
    ROOT=pathlib.Path(root)
    binding=json.loads((ROOT/'source_binding.json').read_text(encoding='utf-8'))
    for item in binding['files']:
        path=pathlib.Path(item['path'])
        if hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:raise RuntimeError('Frozen preparation source changed: '+str(path))
    schema=json.loads((ROOT/'data/claim_schema.json').read_text(encoding='utf-8'))
    cases_list=json.loads((ROOT/'data/cases_private.json').read_text(encoding='utf-8'))['cases'];cases={r['case_id']:r for r in cases_list}
    store=Store(state);token=secrets.token_urlsafe(32);origin=f'http://127.0.0.1:{port}'
    binding_sha=hashlib.sha256((ROOT/'source_binding.json').read_bytes()).hexdigest()
    class Handler(http.server.BaseHTTPRequestHandler):
        def send(self,obj,status=200,typ='application/json; charset=utf-8',filename=None):
            body=obj if isinstance(obj,bytes) else json.dumps(obj,ensure_ascii=False,allow_nan=False).encode()
            self.send_response(status);self.send_header('Content-Type',typ);self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff')
            if filename:self.send_header('Content-Disposition','attachment; filename="'+filename+'"')
            self.end_headers();self.wfile.write(body)
        def do_GET(self):
            parsed=urllib.parse.urlsplit(self.path);path=parsed.path;query=urllib.parse.parse_qs(parsed.query)
            try:
                if path in ['/','/app.js','/style.css']:
                    name={'/':'index.html','/app.js':'app.js','/style.css':'style.css'}[path]
                    return self.send((ROOT/'web'/name).read_bytes(),typ={'index.html':'text/html; charset=utf-8','app.js':'text/javascript; charset=utf-8','style.css':'text/css; charset=utf-8'}[name])
                if path=='/api/config':
                    public=[{k:r[k] for k in ['case_id','index','source_id','filename','sha256','width','height','focus_box']} for r in cases_list]
                    return self.send(dict(cases=public,schema=schema,token=token,test_mode=test_mode,unique_cases=40,total_tasks=44,first_wording_pilot=12,source_binding_sha256=binding_sha))
                if path in ['/api/state','/api/export']:
                    who=annotator(query.get('annotator',['annotator_1'])[0]);latest=store.latest(who)
                    if path=='/api/state':return self.send(dict(annotator=who,latest=latest,complete=len(latest)))
                    rows=store.all_rows(who)
                    for row in rows:row['payload']=json.loads(row['payload'])
                    return self.send(dict(export_time=now(),scope='TRAINING_WORDING_PILOT_ONLY_NOT_INDEPENDENT_TEST',test_mode=test_mode,annotator=who,source_binding_sha256=binding_sha,claim_schema=schema,latest=latest,revision_history=rows,source_cases=[{k:r[k] for k in ['case_id','source_id','filename','sha256','focus_box','width','height']} for r in cases_list],automatic_training=False),filename='local-evidence-'+who.encode('ascii','ignore').decode()+'-'+datetime.datetime.now().strftime('%Y%m%d')+'.json')
                if path.startswith('/image/'):
                    id_=path[len('/image/'):];rec=next((x for x in cases_list if x['source_id']==id_),None)
                    if not rec:return self.send({'error':'图片不存在'},404)
                    return self.send(pathlib.Path(rec['path']).read_bytes(),typ='image/jpeg')
                return self.send({'error':'不存在'},404)
            except (ValueError,KeyError) as e:return self.send({'error':str(e)},400)
        def do_POST(self):
            if self.headers.get('Origin')!=origin or self.headers.get('X-Local-Annotation-Token')!=token:return self.send({'error':'只接受本机页面的明确保存操作。'},403)
            if self.path!='/api/save':return self.send({'error':'不存在'},404)
            try:
                n=int(self.headers.get('Content-Length','0'))
                if not 0<n<=65536:raise ValueError('保存数据大小错误。')
                data=json.loads(self.rfile.read(n));case,payload=validate(data,cases,schema)
                payload=dict(payload,schema_version=schema['version'],schema_sha256=hashlib.sha256((ROOT/'data/claim_schema.json').read_bytes()).hexdigest(),
                             source_binding_sha256=binding_sha,source_id=case['source_id'],image_sha256=case['sha256'],focus_box=case['focus_box'],
                             coordinate_system='original_continuous_xyxy',input_mode='isolated_browser_test' if test_mode else 'user_annotation_interface')
                value=store.save(case['case_id'],data['annotator'],payload,data['expected_revision'],data['request_id'])
                return self.send(dict(ok=True,case_id=case['case_id'],**value))
            except RuntimeError as e:return self.send({'error':str(e)},409)
            except (ValueError,KeyError,TypeError) as e:return self.send({'error':str(e)},400)
        def log_message(self,*args):pass
    with (pathlib.Path(state)/'server_start.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(dict(time=now(),port=port,test_mode=test_mode,root=str(ROOT),source_binding_sha256=binding_sha,training_enabled=False),ensure_ascii=False)+'\n')
    http.server.ThreadingHTTPServer(('127.0.0.1',port),Handler).serve_forever()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default=str(ROOT));p.add_argument('--state');p.add_argument('--port',type=int,default=7957);p.add_argument('--test-mode',action='store_true');a=p.parse_args()
    run(a.root,a.state or str(pathlib.Path(a.root)/'state'),a.port,a.test_mode)
