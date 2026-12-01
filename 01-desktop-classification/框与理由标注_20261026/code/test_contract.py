"""Isolated tests for preservation, label ambiguity, coordinates and export leakage."""
import copy
import datetime
import json
import pathlib
import unittest
from concurrent.futures import ThreadPoolExecutor
import server

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIXTURE = ROOT / 'review' / ('backend_fixture_' + datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))


def image(split='train'):
    return {'id': 'fixture_image', 'split': split, 'width': 440, 'height': 330, 'reference_boxes': [[10, 10, 90, 90]],
            'image_relative_path': 'fixture_only.jpg', 'filename': 'fixture_only.jpg', 'sha256': '1'*64,
            'dates': ['fixture_date'], 'group_id': 'fixture_group'}


def payload():
    return {'status': 'complete', 'coverage': 'partial', 'image_assessment': 'target_present', 'image_reason': '',
            'image_process': '隔离测试整图流程：先看全图。\n再检查局部。',
            'regions': [{'id': 'fixture-region-001', 'box': [20.5, 30.25, 110.75, 170.5],
                         'judgment': 'target', 'reason': '仅用于隔离功能测试，不是人工形态真值。',
                         'analysis_process': '第一步：测试文字关联。\n第二步：测试逐行保留。',
                         'evidence_boxes': [[30, 40, 70, 80]], 'origin': 'drawn_by_user', 'reference_index': None}]}


def enriched(p, im):
    return dict(copy.deepcopy(p), schema_version=server.VERSION, annotator='fixture', dataset_binding_sha256='binding-fixture',
                input_mode='human_annotation_interface', image_sha256=im['sha256'], image_id=im['id'],
                source_split=im['split'], coordinate_system='original_continuous_xyxy')


class Contract(unittest.TestCase):
    def test_valid_fractional_non_square_coordinates(self):
        p = payload()
        self.assertEqual(server.validate(p, image())['regions'][0]['box'], [20.5, 30.25, 110.75, 170.5])

    def test_cannot_turn_unknown_region_into_negative_image(self):
        p = payload()
        p.update(coverage='whole_image_checked', image_assessment='no_target', image_reason='fixture')
        p['regions'][0]['judgment'] = 'uncertain'
        with self.assertRaises(ValueError):
            server.validate(p, image())

    def test_incomplete_reference_not_a_new_confirmation(self):
        p = payload()
        p['regions'][0].update(origin='copied_reference', reference_index=0, judgment='unset', reason='')
        with self.assertRaises(ValueError):
            server.validate(p, image())
        p['status'] = 'draft'
        server.validate(p, image())

    def test_empty_positive_requires_a_box(self):
        p = payload()
        p['regions'] = []
        with self.assertRaises(ValueError):
            server.validate(p, image())

    def test_verified_empty_image_is_explicit(self):
        p = payload()
        p.update(regions=[], image_assessment='no_target', image_reason='已检查整图；fixture', coverage='whole_image_checked')
        server.validate(p, image())
        p['coverage'] = 'partial'
        with self.assertRaises(ValueError):
            server.validate(p, image())

    def test_outside_nan_and_boolean_coordinates_rejected(self):
        for b in [[0, 0, 441, 330], [1, 1, 20, float('nan')], [False, 0, 30, 30], [0, 0, 30, 331], [20, 20, 10, 40]]:
            p = payload()
            p['regions'][0]['box'] = b
            with self.assertRaises(ValueError):
                server.validate(p, image())

    def test_evidence_must_belong_to_its_region(self):
        p = payload()
        p['regions'][0]['evidence_boxes'] = [[0, 0, 40, 40]]
        with self.assertRaises(ValueError):
            server.validate(p, image())

    def test_reasons_are_preserved_literally_not_markup(self):
        p = payload()
        p['regions'][0]['reason'] = '<script>fixture</script>中文理由\n第二行'
        server.validate(p, image())
        store = server.Store(FIXTURE / 'literal', True)
        store.save('fixture', 'fixture_image', p, 0, 'literal-test-request')
        self.assertEqual(store.latest('fixture')['fixture_image']['payload']['regions'][0]['reason'], p['regions'][0]['reason'])

    def test_versions_append_and_retry_is_idempotent(self):
        store = server.Store(FIXTURE / 'versions', True)
        p = payload()
        self.assertEqual(store.save('fixture', 'i', p, 0, 'request-00000001')['revision'], 1)
        self.assertTrue(store.save('fixture', 'i', p, 0, 'request-00000001')['idempotent'])
        p['regions'][0]['reason'] += ' 修改'
        store.save('fixture', 'i', p, 1, 'request-00000002')
        self.assertEqual(len(store.history('fixture')), 2)
        self.assertNotEqual(store.history('fixture')[0]['payload'], store.history('fixture')[1]['payload'])
        self.assertEqual(server.Store(FIXTURE / 'versions', True).latest('fixture')['i']['revision'], 2)

    def test_stale_tab_conflict_keeps_existing_revision(self):
        store = server.Store(FIXTURE / 'conflict', True)
        store.save('fixture', 'i', payload(), 0, 'request-conflict-01')
        with self.assertRaises(RuntimeError):
            store.save('fixture', 'i', payload(), 0, 'request-conflict-02')
        self.assertEqual(len(store.history('fixture')), 1)

    def test_concurrent_saves_do_not_overwrite(self):
        store = server.Store(FIXTURE / 'concurrent', True)
        def attempt(index):
            try:
                store.save('fixture', 'i', payload(), 0, 'parallel-request-' + str(index))
                return 'saved'
            except RuntimeError:
                return 'conflict'
        with ThreadPoolExecutor(2) as pool:
            self.assertCountEqual(list(pool.map(attempt, [1, 2])), ['saved', 'conflict'])
        self.assertEqual(len(store.history('fixture')), 1)

    def test_qa_database_cannot_be_reused_as_human_database(self):
        server.Store(FIXTURE / 'qa_boundary', True)
        with self.assertRaises(RuntimeError):
            server.Store(FIXTURE / 'qa_boundary', False)

    def test_training_export_excludes_dev_uncertain_and_drafts(self):
        images, latest = {}, {}
        for i, kind in enumerate(['train', 'development', 'uncertain', 'draft']):
            im = image('development' if kind == 'development' else 'train')
            im['id'] = 'i' + str(i)
            p = payload()
            if kind == 'uncertain':
                p['regions'][0]['judgment'] = 'uncertain'
                p.update(image_assessment='uncertain', image_reason='fixture')
            if kind == 'draft':
                p['status'] = 'draft'
            images[im['id']] = im
            latest[im['id']] = {'payload': enriched(p, im), 'revision': 1}
        rows = server.training_rows(latest, images, 'binding-fixture')
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['image_id'], 'i0')
        self.assertEqual(rows[0]['human_reason'], payload()['regions'][0]['reason'])
        self.assertEqual(rows[0]['region_analysis_steps'], ['第一步：测试文字关联。', '第二步：测试逐行保留。'])
        self.assertEqual(rows[0]['image_analysis_process'], payload()['image_process'])
        self.assertEqual(server.training_rows(latest, images, 'binding-fixture', True), [])
        self.assertEqual(server.training_rows(latest, images, 'foreign-binding'), [])

    def test_explicit_negative_not_unmarked_background_is_exported(self):
        im = image()
        p = payload()
        p.update(regions=[], image_assessment='no_target', coverage='whole_image_checked', image_reason='fixture explicit negative')
        server.validate(p, im)
        rows = server.training_rows({im['id']: {'payload': enriched(p, im), 'revision': 1}}, {im['id']: im}, 'binding-fixture')
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['sample_kind'], 'explicit_whole_image_negative')


if __name__ == '__main__':
    FIXTURE.mkdir(parents=True, exist_ok=False)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Contract)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    report = {'state': 'PASS' if result.wasSuccessful() else 'FAIL', 'tests': result.testsRun,
              'fixture_root': str(FIXTURE), 'formal_human_annotations': 0,
              'optimizer_updates': 0, 'model_forwards': 0, 'generated_answers': 0}
    (FIXTURE / 'receipt.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    raise SystemExit(0 if result.wasSuccessful() else 1)
