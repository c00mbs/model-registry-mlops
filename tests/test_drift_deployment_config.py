import sys, unittest; sys.path.insert(0,"src")
from model_registry import population_stability_index, ks_statistic, DriftDetector, ModelRegistry, DeploymentSimulator, load_config, validate_config
class T(unittest.TestCase):
 def test_psi_ks_identical_and_shifted(self):
  x=[i/100 for i in range(200)]
  self.assertLess(population_stability_index(x,x),0.01); self.assertEqual(ks_statistic(x,x),0.0)
  y=[v+1 for v in x]; self.assertGreater(population_stability_index(x,y),0.25); self.assertGreater(ks_statistic(x,y),0.45)
  self.assertGreater(ks_statistic(x,[v+10 for v in x]),0.9)
  self.assertTrue(DriftDetector().check(x,y)["drifted"]); self.assertFalse(DriftDetector().check(x,x)["drifted"])
 def test_canary_routing_stable_and_rollback(self):
  r=ModelRegistry({"accuracy":0.8}); r.register("m","1","r1",{"accuracy":0.9}); r.transition("m","1","staging"); r.approve("m","1","rev"); r.transition("m","1","production")
  r.register("m","2","r2",{"accuracy":0.91}); r.transition("m","2","staging"); r.approve("m","2","rev")
  s=DeploymentSimulator(r,"m","2",traffic_percent=50,max_regression=0.02)
  self.assertEqual(s.route("req-1"),"production")  # shadow never serves canary
  s.start_canary(); self.assertEqual(s.route("req-1"),s.route("req-1"))
  obs=s.observe(0.90,0.80); self.assertEqual(obs["action"],"rollback"); self.assertTrue(s.rolled_back); self.assertEqual(s.route("anything"),"production")
 def test_config_validation(self):
  self.assertIn("drift",load_config("config.example.json"))
  with self.assertRaises(ValueError): validate_config({"eval_thresholds":{},"drift":{"psi_threshold":-1,"ks_threshold":0.2},"canary":{"traffic_percent":10,"max_regression":0.02}})
if __name__=="__main__": unittest.main()
