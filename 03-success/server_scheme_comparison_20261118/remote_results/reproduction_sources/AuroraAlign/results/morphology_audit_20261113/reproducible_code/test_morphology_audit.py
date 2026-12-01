import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/morphology_audit'))
from compatibility import banks,judge
class CompatibilityAudit(unittest.TestCase):
 def image(self):
  return dict(features={'local_center':'no','returning_tip':'no','open_curve':'yes'},morphology_labels=['bend'],winding_evidence='absent',arc_continuity='continuous',review_status='auto_unverified',review_reasons=[],contrast='high',confidence=.8)
 def test_all_texts_are_explicitly_mapped(self):
  self.assertEqual(len(banks()),112)
 def test_negative_clause_reverses_observation(self):
  a=self.image();self.assertEqual(judge(a,{'required_conditions':['!winding','open_curve']})[0],'match')
 def test_positive_label_not_assumed_from_source(self):
  a=self.image();a['source_origin']='provided_box'
  self.assertEqual(judge(a,{'required_conditions':['spiral','winding']})[0],'mismatch')
 def test_unmeasured_relation_is_unknown(self):
  self.assertEqual(judge(self.image(),{'required_conditions':['two_edges']})[0],'unknown')
 def test_disagreement_prevents_false_pair(self):
  a=self.image();a.update(review_status='needs_review',review_reasons=['repeat_disagreement'])
  self.assertEqual(judge(a,{'required_conditions':['open_curve']})[0],'unknown')
 def test_explicit_partial(self):
  self.assertEqual(judge(self.image(),{'required_conditions':['open_curve','two_edges']})[0],'partial')
 def test_nonvisual_policy_never_a_match(self):
  self.assertEqual(judge(self.image(),{'required_conditions':['__nonvisual__']})[0],'unknown')
if __name__=='__main__':unittest.main()
