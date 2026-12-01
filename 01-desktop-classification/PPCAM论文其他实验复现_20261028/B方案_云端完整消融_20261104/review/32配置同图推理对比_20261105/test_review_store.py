from pathlib import Path
import tempfile,json,unittest,copy
from review_server import Store,Conflict
ROOT=Path(__file__).resolve().parent
class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=str(ROOT));self.addCleanup(self.tmp.cleanup)
        self.data=json.loads((ROOT/'review_data.json').read_text(encoding='utf-8'));self.store=Store(self.tmp.name,self.data)
        self.model=next(m for m in self.data['models_data'] if any(r['predictions'] for r in m['records']))
        self.row=next(r for r in self.model['records'] if r['predictions'])
        self.payload=dict(image_key=self.row['key'],label=1,box=self.row['predictions'][0]['xyxy'],source_job=self.model['job'],expected_revision=0,note='fixture only',confirmation='explicit_human_save')
    def test_save_roundtrip_preserves_model_source(self):
        r=self.store.save(self.payload);self.assertEqual(r['box'],self.payload['box']);self.assertFalse(r['manually_adjusted']);self.assertEqual(r['source']['job'],self.model['job'])
        self.assertEqual(self.store.all()[r['image_key']]['revision'],1);self.assertEqual(self.store.export()['reviewed_images'],1)
    def test_edit_preserves_history_and_original_candidate(self):
        r=self.store.save(self.payload);p=copy.deepcopy(self.payload);p['box'][0]=min(p['box'][0]+1,p['box'][2]-.1);p['expected_revision']=1
        q=self.store.save(p);self.assertTrue(q['manually_adjusted']);self.assertEqual(q['source']['predicted_boxes'],self.row['predictions']);self.assertEqual(q['revision'],2)
        self.assertEqual(len(list((Path(self.tmp.name)/'state/history'/r['image_key']).glob('*.json'))),2)
    def test_stale_revision_rejected(self):
        self.store.save(self.payload)
        with self.assertRaises(Conflict):self.store.save(self.payload)
    def test_invalid_and_unconfirmed_are_rejected(self):
        for change in [dict(box=[0,0,0,3]),dict(box=[0,0,441,4]),dict(box=[0,0,float('nan'),4]),dict(image_key='../bad'),dict(confirmation=''),dict(label=True)]:
            p={**self.payload,**change}
            with self.assertRaises(AssertionError):self.store.save(p)
        self.assertEqual(self.store.export()['reviewed_images'],0)
    def test_negative_and_uncertain_do_not_receive_boxes(self):
        for label,expected in [(0,'negative'),(None,'uncertain')]:
            p={**self.payload,'label':label,'box':None,'expected_revision':len(self.store.all())}
            r=self.store.save(p);self.assertEqual(r['status'],expected);self.assertIsNone(r['box'])
if __name__=='__main__':unittest.main(verbosity=2)
