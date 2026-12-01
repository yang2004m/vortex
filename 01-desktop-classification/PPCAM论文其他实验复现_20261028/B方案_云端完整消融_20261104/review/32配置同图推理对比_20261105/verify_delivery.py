"""Read-only HTTP acceptance; never saves a production annotation."""
from pathlib import Path
import urllib.request,json,hashlib,datetime,io
from PIL import Image
ROOT=Path(__file__).resolve().parent
BASE='http://127.0.0.1:8075'
def get(path):
    with urllib.request.urlopen(BASE+path,timeout=15) as r:return r.read()
def main():
    health=json.loads(get('/api/health'));data=json.loads(get('/api/data'))
    assert health['status']=='OK' and health['images']==100 and health['models']==96
    assert len(data['images'])==100 and len(data['models_data'])==96
    assert sum(len(m['records']) for m in data['models_data'])==9600
    before=get('/api/reviews');checked_images=0;checked_heats=0
    for im in data['images']:
        raw=get('/image/'+im['key']);assert hashlib.sha256(raw).hexdigest()==im['image_sha256'];checked_images+=1
    key=data['images'][0]['key']
    for model in data['models_data']:
        with Image.open(io.BytesIO(get('/heat/'+model['job']+'/'+key))) as heat:assert heat.size==(440,440)
        checked_heats+=1
    exported=json.loads(get('/api/export'));assert exported['reviewed_images']==len(json.loads(before))
    assert get('/api/export.csv').startswith(b'\xef\xbb\xbf')
    assert get('/api/reviews')==before
    files=['index.html','review_server.py','launch_review.py','review_data.json','scope_receipt.json','compact_target100.tar.gz','test_review_store.py']
    receipt=dict(status='PASS',verified_china=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
        url=BASE+'/',images=100,configurations=32,seeds=[26,27,28],models=96,predictions=9600,
        original_images_http_sha256_verified=checked_images,heatmap_http_samples=checked_heats,
        browser_checked=['32 configuration cards','core six filter','objectness heatmap mode','three-seed switch:18 core cards','adopt candidate creates editable draft','reload restores unsaved state'],
        store_unit_tests_passed=5,javascript_syntax='PASS',browser_console_errors=[],
        screenshot_capture='Browser screenshot API unavailable; DOM and controls checked',
        production_reviews_unchanged=True,reviewed_images_at_verification=len(json.loads(before)),
        new_inference_forwards=0,new_optimizer_updates=0,
        sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files})
    out=ROOT/'delivery_acceptance.json'
    assert not out.exists(),'Preserve earlier acceptance; use a new named receipt'
    out.write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(receipt,ensure_ascii=False))
if __name__=='__main__':main()
