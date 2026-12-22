import sys, unittest; sys.path.insert(0,"src")
from model_registry import ModelRegistry, GateError
def reg(metrics=None):
 r=ModelRegistry({"accuracy":0.80}); r.register("m","1","run1",metrics or {"accuracy":0.9}); return r
class T(unittest.TestCase):
 def test_happy_path_requires_approval(self):
  r=reg(); r.transition("m","1","staging")
  with self.assertRaises(GateError): r.transition("m","1","production")
  r.approve("m","1","reviewer"); r.transition("m","1","production"); self.assertEqual(r.production("m").version,"1")
 def test_below_threshold_blocked(self):
  r=reg({"accuracy":0.5})
  with self.assertRaises(GateError): r.transition("m","1","staging")
 def test_illegal_transition_and_supersede_rollback(self):
  r=reg()
  with self.assertRaises(GateError): r.transition("m","1","production")
  r.transition("m","1","staging"); r.approve("m","1","rev"); r.transition("m","1","production")
  r.register("m","2","run2",{"accuracy":0.92}); r.transition("m","2","staging"); r.approve("m","2","rev"); r.transition("m","2","production")
  self.assertEqual(r.get("m","1").state,"archived")
  r.rollback("m","1"); self.assertEqual(r.production("m").version,"1")
if __name__=="__main__": unittest.main()
