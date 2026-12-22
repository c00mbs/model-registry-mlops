import sys, unittest; sys.path.insert(0,"src")
from model_registry import ExperimentTracker, AuditLog
class T(unittest.TestCase):
 def test_run_params_metrics_artifact_lineage(self):
  a=AuditLog(); t=ExperimentTracker(a); p=t.create_run("exp",run_id="p1"); t.log_param("p1","lr",0.01); t.log_metric("p1","accuracy",0.9); h=t.log_artifact("p1","model.bin",b"abc"); t.finish("p1")
  c=t.create_run("exp",parent_run_id="p1",run_id="c1")
  self.assertEqual(len(h),64); self.assertEqual(t.ancestry("c1"),["p1","c1"]); self.assertTrue(a.verify())
 def test_param_conflict_and_finished_run(self):
  t=ExperimentTracker(); t.create_run("e",run_id="r"); t.log_param("r","x",1)
  with self.assertRaises(ValueError): t.log_param("r","x",2)
  t.finish("r")
  with self.assertRaises(ValueError): t.log_metric("r","accuracy",0.5)
 def test_best_run(self):
  t=ExperimentTracker()
  for rid,v in [("a",0.8),("b",0.95)]:
   t.create_run("e",run_id=rid); t.log_metric(rid,"accuracy",v); t.finish(rid)
  self.assertEqual(t.best_run("e","accuracy").run_id,"b")
if __name__=="__main__": unittest.main()
