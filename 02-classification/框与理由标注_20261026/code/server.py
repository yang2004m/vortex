"""Local box + human reason editor. No model or automatic training is present."""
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

ROOT = pathlib.Path(__file__).resolve().parents[1]
VERSION = 'box-reason-v2'
JUDGMENTS = {'target', 'non_target', 'uncertain', 'unset'}


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def digest(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def who(value):
    if not isinstance(value, str) or not re.fullmatch(r'[\w.-]{1,40}', value):
        raise ValueError('标注者代号请用1—40个汉字、字母、数字、点或短横线。')
    return value


def text(value, field, limit=3000):
    if not isinstance(value, str) or len(value) > limit:
        raise ValueError(field + '应为文字，且不超过' + str(limit) + '字。')
    return value


def box(value, bounds, field='框'):
    if not isinstance(value, list) or len(value) != 4 or any(
        isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in value
    ):
        raise ValueError(field + '坐标无效。')
    x1, y1, x2, y2 = value
    if not (bounds[0] <= x1 < x2 <= bounds[2] and bounds[1] <= y1 < y2 <= bounds[3]
            and x2 - x1 >= 2 and y2 - y1 >= 2):
        raise ValueError(field + '必须在图片/目标范围内，宽高至少2个原图像素。')
    return value


def validate(payload, image):
    if not isinstance(payload, dict):
        raise ValueError('标注内容无效。')
    if set(payload) != {'status', 'coverage', 'image_assessment', 'image_reason', 'image_process', 'regions'}:
        raise ValueError('标注字段与当前版本不一致，请刷新。')
    if payload['status'] not in {'draft', 'complete'}:
        raise ValueError('保存状态无效。')
    if payload['coverage'] not in {'partial', 'whole_image_checked'}:
        raise ValueError('检查范围无效。')
    if payload['image_assessment'] not in {'target_present', 'no_target', 'uncertain', 'unset'}:
        raise ValueError('整图判断无效。')
    text(payload['image_reason'], '整图说明')
    text(payload['image_process'], '整图分析流程', 6000)
    regions = payload['regions']
    if not isinstance(regions, list) or len(regions) > 100:
        raise ValueError('每张图最多保存100个区域。')
    ids = set()
    for i, region in enumerate(regions):
        if not isinstance(region, dict) or set(region) != {'id', 'box', 'judgment', 'reason', 'analysis_process', 'evidence_boxes', 'origin', 'reference_index'}:
            raise ValueError('区域字段不完整。')
        rid = region['id']
        if not isinstance(rid, str) or not re.fullmatch(r'[A-Za-z0-9_-]{8,80}', rid) or rid in ids:
            raise ValueError('区域编号无效或重复。')
        ids.add(rid)
        box(region['box'], [0, 0, image['width'], image['height']])
        if region['judgment'] not in JUDGMENTS:
            raise ValueError('区域判断无效。')
        text(region['reason'], '区域理由')
        text(region['analysis_process'], '区域判断步骤', 6000)
        if region['origin'] not in {'drawn_by_user', 'copied_reference'}:
            raise ValueError('区域来源无效。')
        ref = region['reference_index']
        if region['origin'] == 'copied_reference':
            if isinstance(ref, bool) or not isinstance(ref, int) or not 0 <= ref < len(image['reference_boxes']):
                raise ValueError('旧框来源编号无效。')
        elif ref is not None:
            raise ValueError('新画框不能声称来自某个旧框。')
        evidence = region['evidence_boxes']
        if not isinstance(evidence, list) or len(evidence) > 10:
            raise ValueError('每个区域最多保存10个依据框。')
        for ev in evidence:
            box(ev, region['box'], '依据框')
        if payload['status'] == 'complete' and (region['judgment'] == 'unset' or not region['reason'].strip()):
            raise ValueError(f'第{i + 1}个框还没有选择判断或填写理由。可以先暂存。')
    if payload['status'] == 'complete':
        assessment = payload['image_assessment']
        if assessment == 'unset':
            raise ValueError('请选择整图判断；看不清时可以选“无法确定”。')
        positives = [r for r in regions if r['judgment'] == 'target']
        if assessment == 'target_present' and not positives:
            raise ValueError('整图选择了“有目标”，请至少确认一个目标框。')
        if assessment != 'target_present' and positives:
            raise ValueError('已有确认的目标框，请将整图判断改为“有目标”。')
        if assessment == 'no_target' and payload['coverage'] != 'whole_image_checked':
            raise ValueError('要确认整图没有目标，请先检查整张图片并勾选相应选项。')
        if assessment == 'no_target' and any(r['judgment'] != 'non_target' for r in regions):
            raise ValueError('图内仍有不确定的区域，不能同时确认整图没有目标；可改为“无法确定”。')
        if assessment in {'no_target', 'uncertain'} and not payload['image_reason'].strip():
            raise ValueError('请简短说明整图没有目标或无法确定的依据。')
    return payload


class Store:
    def __init__(self, path, test_mode=False):
        self.path = pathlib.Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.db = self.path / 'annotations.sqlite3'
        with self.connect() as db:
            db.executescript('''CREATE TABLE IF NOT EXISTS revisions (
              seq INTEGER PRIMARY KEY AUTOINCREMENT, annotator TEXT NOT NULL,
              image_id TEXT NOT NULL, revision INTEGER NOT NULL, request_id TEXT UNIQUE NOT NULL,
              payload TEXT NOT NULL, timestamp TEXT NOT NULL,
              UNIQUE(annotator,image_id,revision));
              CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);''')
            purpose = 'isolated_QA' if test_mode else 'human_annotation'
            db.execute('INSERT OR IGNORE INTO settings(key,value) VALUES(?,?)', ('purpose', purpose))
            actual = db.execute('SELECT value FROM settings WHERE key=?', ('purpose',)).fetchone()['value']
            if actual != purpose:
                raise RuntimeError('QA测试和正式人工标注必须使用不同状态目录。')

    def connect(self):
        db = sqlite3.connect(self.db, timeout=15)
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA journal_mode=WAL')
        db.execute('PRAGMA synchronous=FULL')
        return db

    def latest(self, annotator):
        with self.connect() as db:
            rows = db.execute('''SELECT a.* FROM revisions a JOIN
              (SELECT image_id,MAX(revision) r FROM revisions WHERE annotator=? GROUP BY image_id) b
              ON a.image_id=b.image_id AND a.revision=b.r WHERE a.annotator=?''', (annotator, annotator)).fetchall()
        return {r['image_id']: {'payload': json.loads(r['payload']), 'revision': r['revision'],
                               'timestamp': r['timestamp']} for r in rows}

    def history(self, annotator, image_id=None):
        with self.connect() as db:
            sql = 'SELECT * FROM revisions WHERE annotator=?'
            params = [annotator]
            if image_id is not None:
                sql += ' AND image_id=?'
                params.append(image_id)
            rows = db.execute(sql + ' ORDER BY seq', params).fetchall()
        return [{**dict(r), 'payload': json.loads(r['payload'])} for r in rows]

    def save(self, annotator, image_id, payload, expected_revision, request_id):
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False)
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            existing = db.execute('SELECT * FROM revisions WHERE request_id=?', (request_id,)).fetchone()
            if existing:
                if (existing['annotator'], existing['image_id'], existing['payload']) != (annotator, image_id, encoded):
                    raise ValueError('同一保存编号的内容发生变化，请重新保存。')
                return {'revision': existing['revision'], 'timestamp': existing['timestamp'], 'idempotent': True}
            revision = db.execute('SELECT COALESCE(MAX(revision),0) r FROM revisions WHERE annotator=? AND image_id=?',
                                  (annotator, image_id)).fetchone()['r']
            if revision != expected_revision:
                raise RuntimeError('此图已在另一页面修改。请下载/保留当前草稿，再刷新核对；旧版本仍在。')
            timestamp = now()
            db.execute('INSERT INTO revisions(annotator,image_id,revision,request_id,payload,timestamp) VALUES(?,?,?,?,?,?)',
                       (annotator, image_id, revision + 1, request_id, encoded, timestamp))
        return {'revision': revision + 1, 'timestamp': timestamp, 'idempotent': False}


def training_rows(latest, images, binding_sha, test_mode=False):
    """Only explicit complete train labels. Unknown background is never a negative."""
    rows = []
    for image_id, revision in sorted(latest.items()):
        image = images[image_id]
        payload = revision['payload']
        if (test_mode or image['split'] != 'train' or payload['status'] != 'complete'
                or payload.get('input_mode') != 'human_annotation_interface'
                or payload.get('dataset_binding_sha256') != binding_sha):
            continue
        common = {k: payload[k] for k in ['schema_version', 'annotator', 'dataset_binding_sha256',
                                         'input_mode', 'image_sha256', 'image_id', 'source_split',
                                         'coordinate_system']}
        common.update(image_relative_path=image['image_relative_path'], filename=image['filename'],
                      dates=image['dates'], group_id=image['group_id'], revision=revision['revision'],
                      coverage=payload['coverage'], image_width=image['width'], image_height=image['height'],
                      image_analysis_process=payload['image_process'],
                      image_analysis_steps=[line.strip() for line in payload['image_process'].splitlines() if line.strip()],
                      human_reason_is_region_specific=True, not_independent_test=True,
                      automatic_training=False)
        for region in payload['regions']:
            if region['judgment'] in {'target', 'non_target'}:
                rows.append(dict(common, sample_kind='region_judgment', region_id=region['id'],
                                 box_xyxy=region['box'], label=region['judgment'],
                                 human_reason=region['reason'], evidence_boxes_xyxy=region['evidence_boxes'],
                                 region_analysis_process=region['analysis_process'],
                                 region_analysis_steps=[line.strip() for line in region['analysis_process'].splitlines() if line.strip()],
                                 step_extraction='Nonempty human-written lines; no model inferred steps.',
                                 box_origin=region['origin'], reference_index=region['reference_index']))
        if payload['image_assessment'] == 'no_target' and payload['coverage'] == 'whole_image_checked':
            rows.append(dict(common, sample_kind='explicit_whole_image_negative',
                             box_xyxy=[0, 0, image['width'], image['height']], label='non_target',
                             human_reason=payload['image_reason'], evidence_boxes_xyxy=[]))
    return rows


def run(root, state, port, test_mode=False):
    root = pathlib.Path(root).resolve()
    binding = json.loads((root / 'source_binding.json').read_text(encoding='utf-8'))
    for item in binding['files']:
        path = (root / item['path']).resolve()
        if root not in path.parents or digest(path) != item['sha256']:
            raise RuntimeError('程序或数据校验未通过：' + item['path'])
    binding_sha = digest(root / 'source_binding.json')
    manifest = json.loads((root / 'data/manifest.json').read_text(encoding='utf-8'))
    images = {r['id']: r for r in manifest['records']}
    store = Store(state, test_mode)
    origin = f'http://127.0.0.1:{port}'
    token = secrets.token_urlsafe(32)

    class Handler(http.server.BaseHTTPRequestHandler):
        def send(self, value, status=200, content_type='application/json; charset=utf-8', filename=None):
            body = value if isinstance(value, bytes) else json.dumps(value, ensure_ascii=False, allow_nan=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Referrer-Policy', 'no-referrer')
            self.send_header('Content-Security-Policy', "default-src 'self'; img-src 'self' blob:; style-src 'self'; script-src 'self'; connect-src 'self'; object-src 'none'; frame-ancestors 'none'")
            if filename:
                self.send_header('Content-Disposition', 'attachment; filename="' + filename + '"')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            parsed = urllib.parse.urlsplit(self.path)
            query = urllib.parse.parse_qs(parsed.query)
            path = parsed.path
            try:
                if path in {'/', '/app.js', '/style.css'}:
                    name = {'/': 'index.html', '/app.js': 'app.js', '/style.css': 'style.css'}[path]
                    return self.send((root / 'web' / name).read_bytes(), content_type={
                        'index.html': 'text/html; charset=utf-8', 'app.js': 'text/javascript; charset=utf-8',
                        'style.css': 'text/css; charset=utf-8'}[name])
                if path == '/api/config':
                    public = [{k: r[k] for k in ['id', 'filename', 'sha256', 'width', 'height', 'dates',
                                                'group_id', 'split', 'reference_boxes']} for r in images.values()]
                    return self.send({'schema_version': VERSION, 'images': public, 'token': token,
                                      'test_mode': test_mode, 'binding_sha256': binding_sha,
                                      'training_enabled': False})
                if path.startswith('/image/'):
                    image = images.get(path[len('/image/'):])
                    if image is None:
                        return self.send({'error': '图片不存在。'}, 404)
                    return self.send((root / image['image_relative_path']).read_bytes(), content_type='image/jpeg')
                if path in {'/api/state', '/api/history', '/api/export', '/api/training-export'}:
                    annotator = who(query.get('annotator', ['我的标注'])[0])
                    latest = store.latest(annotator)
                    if path == '/api/state':
                        return self.send({'latest': latest})
                    if path == '/api/history':
                        image_id = query.get('image_id', [None])[0]
                        return self.send({'revisions': store.history(annotator, image_id)})
                    if path == '/api/training-export':
                        rows = training_rows(latest, images, binding_sha, test_mode)
                        raw = ''.join(json.dumps(r, ensure_ascii=False, allow_nan=False) + '\n' for r in rows).encode('utf-8')
                        return self.send(raw, content_type='application/x-ndjson; charset=utf-8', filename='training-candidates.jsonl')
                    return self.send({'schema_version': VERSION, 'exported_at': now(), 'annotator': annotator,
                                      'dataset_binding_sha256': binding_sha, 'test_mode': test_mode,
                                      'images': list(images.values()), 'latest': latest,
                                      'revision_history': store.history(annotator),
                                      'training_candidate_count': len(training_rows(latest, images, binding_sha, test_mode)),
                                      'uncertain_is_not_negative': True, 'unmarked_is_not_negative': True,
                                      'development_is_not_training': True, 'automatic_training': False},
                                     filename='box-and-human-reason.json')
                return self.send({'error': '地址不存在。'}, 404)
            except (ValueError, KeyError) as error:
                return self.send({'error': str(error)}, 400)

        def do_POST(self):
            if self.headers.get('Origin') != origin or self.headers.get('X-Annotation-Token') != token:
                return self.send({'error': '只接受本机标注页面的明确保存操作。'}, 403)
            if self.path != '/api/save':
                return self.send({'error': '地址不存在。'}, 404)
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 524288:
                    raise ValueError('保存内容过大或为空。')
                data = json.loads(self.rfile.read(length))
                if data.get('schema_version') != VERSION:
                    raise ValueError('页面版本已变化，请刷新。')
                annotator = who(data.get('annotator'))
                image = images.get(data.get('image_id'))
                if image is None:
                    raise ValueError('图片不存在。')
                revision = data.get('expected_revision')
                if isinstance(revision, bool) or not isinstance(revision, int) or revision < 0:
                    raise ValueError('版本号无效。')
                request_id = data.get('request_id')
                if not isinstance(request_id, str) or not re.fullmatch(r'[A-Za-z0-9-]{16,80}', request_id):
                    raise ValueError('保存编号无效。')
                payload = validate(data.get('payload'), image)
                payload = dict(payload, schema_version=VERSION, annotator=annotator,
                               image_id=image['id'], image_sha256=image['sha256'],
                               source_split=image['split'], coordinate_system='original_continuous_xyxy',
                               dataset_binding_sha256=binding_sha,
                               input_mode='isolated_QA_not_human_annotation' if test_mode else 'human_annotation_interface',
                               interpretation='Region-specific human judgment; not physical vortex ground truth or a universal rule.')
                saved = store.save(annotator, image['id'], payload, revision, request_id)
                return self.send(dict(ok=True, image_id=image['id'], **saved))
            except RuntimeError as error:
                return self.send({'error': str(error)}, 409)
            except (ValueError, KeyError, TypeError) as error:
                return self.send({'error': str(error)}, 400)

        def log_message(self, fmt, *args):
            if args and str(args[1] if len(args) > 1 else '') not in {'200', '304'}:
                print(fmt % args, flush=True)

    server = http.server.ThreadingHTTPServer(('127.0.0.1', port), Handler)
    with (pathlib.Path(state) / 'server_start.jsonl').open('a', encoding='utf-8') as out:
        out.write(json.dumps({'time': now(), 'port': port, 'root': str(root), 'test_mode': test_mode,
                              'binding_sha256': binding_sha, 'automatic_training': False}) + '\n')
    print(json.dumps({'url': origin, 'test_mode': test_mode, 'images': len(images),
                      'training_enabled': False}), flush=True)
    server.serve_forever()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default=str(ROOT))
    parser.add_argument('--state')
    parser.add_argument('--port', type=int, default=7959)
    parser.add_argument('--test-mode', action='store_true')
    args = parser.parse_args()
    run(args.root, args.state or str(pathlib.Path(args.root) / 'state'), args.port, args.test_mode)
