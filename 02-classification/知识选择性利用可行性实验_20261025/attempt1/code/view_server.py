import argparse,http.server,json,mimetypes,pathlib,urllib.parse
ROOT=pathlib.Path(__file__).resolve().parents[1]

def status():
    events=[]
    p=ROOT/'results/events.jsonl'
    if p.exists():
        with p.open(encoding='utf-8') as f:
            for line in f:
                try:events.append(json.loads(line))
                except json.JSONDecodeError:pass
    state='准备中'
    if events:state=events[-1]['kind']
    if (ROOT/'review/numeric_audit.json').exists():state='数值完成，等待读图验收'
    if (ROOT/'review/completion_receipt.json').exists():state='已完成'
    if (ROOT/'review/supervisor_exit.json').exists():
        x=json.loads((ROOT/'review/supervisor_exit.json').read_text(encoding='utf-8'))
        if x['exit_code']!=0:state='运行停止，请检查错误记录'
    completed=[x for x in events if x['kind']=='update_complete']
    previous=ROOT/'review/previous_attempt.json'
    replay=json.loads(previous.read_text(encoding='utf-8'))['completed_optimizer_updates'] if previous.exists() else 0
    return dict(state=state,last=events[-1] if events else {},completed_updates=len(completed),all_attempt_completed_updates=len(completed)+replay,known_replayed_updates=min(len(completed),replay),prior_attempt_completed_updates=replay,amp_skips=sum(e['kind']=='amp_skipped_update' for e in events),detector_updates=sum(x.get('component')=='detector' for x in completed),head_updates=sum(x.get('component')=='head' for x in completed),generations=0)

PAGE='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>知识选择性利用实验</title><style>body{max-width:1180px;margin:24px auto;padding:0 18px;font:16px/1.6 system-ui;color:#20303c;background:#f6f8fa}section{background:white;padding:20px;margin:18px 0;border-radius:10px}table{border-collapse:collapse;width:100%}td,th{padding:8px;border-bottom:1px solid #ddd;text-align:left}.panels{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}svg{width:100%;background:black}select{padding:7px;margin:6px}small{color:#52616b}</style><h1>知识选择性利用：第一轮可行性实验</h1><p>约50张 / 275张训练图；46张已使用开发图。此页只读，实验不构成独立盲测。</p><section id="progress">正在读取…</section><section><h2>对照结果</h2><div id="results">训练完成后显示。</div></section><section><h2>病例核对</h2><select id="regime"><option value="full">275张训练</option><option value="few">小样本训练</option></select><select id="condition"><option value="related">相关知识</option><option value="none">无知识</option><option value="unrelated">无关文本</option><option value="wrong_brightness">亮度误导</option><option value="paraphrase">等义改写</option><option value="wrong_count_heldout">未训练的数量误导</option></select><select id="case"></select><div id="panels" class="panels"></div><small>绿色：原人工框；金色：模型预测。坐标为原图连续坐标，不显示成新增人工标注。</small></section><p><a href="/可行性实验报告.md">实验报告</a> · <a href="/results/comparison.csv">对照CSV</a> · <a href="/results/training_loss.csv">训练损失CSV</a> · <a href="/results/prediction_coordinates.csv">原坐标CSV</a> · <a href="/protocol.json">固定方案</a></p><script>
const names={M0_visual:'纯视觉',M1_fusion:'普通图文融合',M2_selective:'知识影响机制'};let labels=[];
async function get(p){let r=await fetch(p,{cache:'no-store'});if(!r.ok)return null;return r.json()}
function pct(x){return (x*100).toFixed(2)+'%'}
async function refresh(){let s=await get('/status');document.querySelector('#progress').textContent=`${s.state}；本尝试完成 ${s.completed_updates} 次更新（检测器 ${s.detector_updates}，对照分支 ${s.head_updates}）；所有尝试实际完成 ${s.all_attempt_completed_updates} 次，当前包含已重放 ${s.known_replayed_updates} 次。原尝试完成 ${s.prior_attempt_completed_updates} 次保留；本尝试AMP跳步 ${s.amp_skips} 次单列。生成调用：0。`;
let html='<table><tr><th>训练档</th><th>方法</th><th>文本</th><th>全目标F1</th><th>单框F1</th><th>多框任意命中F1</th><th>负图FP/图</th></tr>';
for(let regime of ['few','full'])for(let method of Object.keys(names)){let d=await get(`/results/head_predictions/${regime}_${method}.json`);if(!d)continue;for(let c of ['none','related','wrong_brightness','wrong_count_heldout']){let m=d.conditions[c].metrics;html+=`<tr><td>${regime}</td><td>${names[method]}</td><td>${c}</td><td>${pct(m.all.f1)}</td><td>${pct(m.single.f1)}</td><td>${pct(m.multi.any_f1)}</td><td>${m.negative.fp_per_image}</td></tr>`}}
document.querySelector('#results').innerHTML=html+'</table>';}
function panel(rec,boxes,title){return '<div><b>'+title+'</b><svg viewBox="0 0 '+rec.width+' '+rec.height+'"><image href="/image/'+rec.id+'" width="'+rec.width+'" height="'+rec.height+'"/>'+boxes.map(b=>'<rect x="'+b[0]+'" y="'+b[1]+'" width="'+(b[2]-b[0])+'" height="'+(b[3]-b[1])+'" fill="none" stroke="'+(title==='人工框'?'#29ee88':'#ffcc33')+'" stroke-width="2"/>').join('')+'</svg><small>'+JSON.stringify(boxes)+'</small></div>'}
async function draw(){let id=document.querySelector('#case').value,rec=labels.find(r=>r.id===id);if(!rec)return;let html=panel(rec,rec.boxes,'人工框');for(let method of Object.keys(names)){let d=await get(`/results/head_predictions/${document.querySelector('#regime').value}_${method}.json`),row=d?.conditions[document.querySelector('#condition').value]?.records.find(r=>r.id===id);html+=panel(rec,row?.boxes||[],names[method]+(row?'':'（尚无结果）'));}document.querySelector('#panels').innerHTML=html;}
async function init(){labels=(await get('/data/development_labels.json')).records;document.querySelector('#case').innerHTML=labels.map(r=>'<option value="'+r.id+'">'+r.filename+'（'+r.boxes.length+'框）</option>').join('');for(let id of ['case','condition','regime'])document.querySelector('#'+id).onchange=draw;await refresh();await draw();setInterval(refresh,15000)}init();</script></html>'''

class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        rel=urllib.parse.unquote(urllib.parse.urlsplit(self.path).path)
        if rel=='/':body=PAGE.encode();typ='text/html; charset=utf-8'
        elif rel=='/status':body=json.dumps(status(),ensure_ascii=False).encode();typ='application/json; charset=utf-8'
        elif rel.startswith('/image/'):
            id_=rel.split('/')[-1];data=json.loads((ROOT/'data/development_inputs.json').read_text(encoding='utf-8'))
            rec=next((r for r in data['records'] if r['id']==id_),None)
            if rec is None:self.send_error(404);return
            body=pathlib.Path(rec['path']).read_bytes();typ='image/jpeg'
        else:
            p=(ROOT/rel.lstrip('/')).resolve()
            if not p.is_relative_to(ROOT) or not p.is_file() or p.suffix not in ['.json','.md','.csv'] or any(x in p.parts for x in ['assets','code','logs']):self.send_error(404);return
            body=p.read_bytes();typ=mimetypes.guess_type(str(p))[0] or 'application/octet-stream'
        self.send_response(200);self.send_header('Content-Type',typ);self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(body)
    def log_message(self,*args):pass

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--status',action='store_true');parser.add_argument('--port',type=int,default=7956);args=parser.parse_args()
    if args.status:print(json.dumps(status(),ensure_ascii=True))
    else:http.server.ThreadingHTTPServer(('127.0.0.1',args.port),Handler).serve_forever()
