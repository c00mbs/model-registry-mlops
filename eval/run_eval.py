import json, random, sys
sys.path.insert(0,"src")
from model_registry import DriftDetector, ModelRegistry, GateError, DeploymentSimulator
def main():
 cfg=json.load(open("eval/cases.json")); rng=random.Random(cfg["seed"]); det=DriftDetector()
 tp=fp=tn=fn=0
 for i in range(cfg["stable_cases"]):
  ref=[rng.gauss(0,1) for _ in range(cfg["sample_size"])]; cur=[rng.gauss(0,1) for _ in range(cfg["sample_size"])]
  if det.check(ref,cur)["drifted"]: fp+=1
  else: tn+=1
 for i in range(cfg["shifted_cases"]):
  shift=cfg["shifts"][i%len(cfg["shifts"])]
  ref=[rng.gauss(0,1) for _ in range(cfg["sample_size"])]; cur=[rng.gauss(shift,1) for _ in range(cfg["sample_size"])]
  if det.check(ref,cur)["drifted"]: tp+=1
  else: fn+=1
 precision=tp/(tp+fp) if tp+fp else 1.0; recall=tp/(tp+fn) if tp+fn else 1.0
 # Gate correctness: (metrics, approve, path, expected_allowed)
 gates=[({"accuracy":0.9},True,["staging","production"],True),({"accuracy":0.9},False,["staging","production"],False),
        ({"accuracy":0.5},True,["staging"],False),({"accuracy":0.9},True,["production"],False),
        ({},True,["staging"],False),({"accuracy":0.85},True,["staging","archived"],True),
        ({"accuracy":0.79},True,["staging"],False),({"accuracy":0.80},True,["staging"],True)]
 gate_ok=0
 for metrics,approve,path,expected in gates:
  r=ModelRegistry({"accuracy":0.80}); r.register("m","1","run",metrics)
  if approve: r.approve("m","1","reviewer")
  allowed=True
  try:
   for step in path: r.transition("m","1",step)
  except GateError: allowed=False
  gate_ok+= int(allowed==expected)
 # Rollback scenarios: regression above/below limit
 rollback_ok=0; scenarios=[(0.90,0.80,True),(0.90,0.89,False),(0.90,0.879,True),(0.90,0.90,False),(0.90,0.95,False)]
 for prod,can,expect in scenarios:
  r=ModelRegistry({"accuracy":0.8}); r.register("m","1","r1",{"accuracy":0.9}); r.transition("m","1","staging"); r.approve("m","1","rev"); r.transition("m","1","production")
  r.register("m","2","r2",{"accuracy":0.91}); r.transition("m","2","staging"); r.approve("m","2","rev")
  s=DeploymentSimulator(r,"m","2",traffic_percent=10,max_regression=0.02); s.start_canary(); s.observe(prod,can)
  rollback_ok+= int(s.rolled_back==expect)
 result={"drift":{"tp":tp,"fp":fp,"tn":tn,"fn":fn,"precision":round(precision,4),"recall":round(recall,4)},
         "gates":{"correct":gate_ok,"total":len(gates),"accuracy":round(gate_ok/len(gates),4)},
         "rollback":{"correct":rollback_ok,"total":len(scenarios),"accuracy":round(rollback_ok/len(scenarios),4)}}
 print(json.dumps(result,indent=2,sort_keys=True)); return result
if __name__=="__main__": main()
