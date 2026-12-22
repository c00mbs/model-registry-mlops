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
 result.update(adversarial_eval()); result.update(model_kinds_eval())
 print(json.dumps(result,indent=2,sort_keys=True)); return result

def adversarial_eval():
    """Bad-data gates: every planted defect must be quarantined or blocked."""
    import os, tempfile
    from model_registry import FeatureSchema, FileStore, StoreError, ingest_file
    from model_registry.cli import DEMO_SCHEMA, run_demo
    tmp = tempfile.mkdtemp()
    good = [{"id": f"g{i}", "x1": (i % 13) / 10 - 0.6, "x2": (i % 7) / 10 - 0.3,
             "label": i % 2} for i in range(80)]
    defects = [
        {"id": "d1", "x1": "NaN", "x2": 0, "label": 1},
        {"id": "d2", "x1": 0, "x2": "-inf", "label": 0},
        {"id": "d3", "x1": True, "x2": 0, "label": 1},
        {"id": "g0", "x1": 0, "x2": 0, "label": 0},
        {"id": "d5", "x1": 0, "label": 1},
        {"id": "d6", "x1": 0, "x2": 0, "label": 1, "extra": 9},
        {"id": "d7", "x1": 0, "x2": 0, "label": 7},
        {"id": "d8", "x1": -999, "x2": 0, "label": 1},
        {"id": "d9", "x1": "x", "x2": 0, "label": 0},
        {"id": None, "x1": 0, "x2": 0, "label": 0},
    ]
    path = os.path.join(tmp, "adv.jsonl")
    with open(path, "w") as fh:
        for row in good + defects:
            fh.write(json.dumps(row) + "\n")
        fh.write("{broken json\n")
    accepted, report = ingest_file(path, DEMO_SCHEMA)
    quarantine_ok = (len(accepted) == 80 and report["rows_quarantined"] == 11)
    # Dataset-level gates
    gate_cases = []
    datasets = {
        "label_leakage:x1": [{"id": str(i), "x1": float(i % 2), "x2": i / 50,
                              "label": i % 2} for i in range(100)],
        "class_balance": [{"id": str(i), "x1": i / 50, "x2": (i % 9) / 10,
                           "label": 1} for i in range(100)],
        "duplicate_ratio": [{"id": str(i), "x1": 0.5, "x2": 0.5,
                             "label": i % 2} for i in range(100)],
        "constant_feature:x2": [{"id": str(i), "x1": i / 50, "x2": 1.0,
                                 "label": i % 2} for i in range(100)],
    }
    for expected_gate, rows in datasets.items():
        p = os.path.join(tmp, "ds.jsonl")
        with open(p, "w") as fh:
            fh.write("\n".join(json.dumps(r) for r in rows))
        _, rep = ingest_file(p, DEMO_SCHEMA)
        failed = {g["gate"] for g in rep["dataset_gates"] if not g["passed"]}
        gate_cases.append(expected_gate in failed)
    # Schema compatibility cases: (proposed features, expected breaking)
    base = FeatureSchema("s", "1", [{"name": "x", "type": "float", "min": -1, "max": 1}])
    schema_cases = [
        ([{"name": "x", "type": "float", "min": -1, "max": 1},
          {"name": "y", "type": "float"}], False),
        ([{"name": "y", "type": "float"}], True),
        ([{"name": "x", "type": "int", "min": -1, "max": 1}], True),
        ([{"name": "x", "type": "float", "min": 0, "max": 1}], True),
        ([{"name": "x", "type": "float", "min": -2, "max": 2}], False),
    ]
    schema_ok = sum(
        base.compatibility(FeatureSchema("s", "2", feats))["is_breaking"] == expected
        for feats, expected in schema_cases)
    # End-to-end demo decisions + store tamper detection
    demo = run_demo(os.path.join(tmp, "demo"))
    decisions = [s["result"].get("decision") for s in demo["stages"]
                 if isinstance(s["result"], dict) and "decision" in s["result"]]
    store_path = os.path.join(tmp, "demo", "registry.json")
    with open(store_path) as fh:
        envelope = json.load(fh)
    envelope["payload"]["models"] = {}
    tampered = os.path.join(tmp, "tampered.json")
    with open(tampered, "w") as fh:
        json.dump(envelope, fh)
    try:
        FileStore(tampered).load()
        tamper_detected = False
    except StoreError:
        tamper_detected = True
    return {
        "adversarial_quarantine": {"planted_defects": 11,
                                   "quarantined": report["rows_quarantined"],
                                   "good_rows_accepted": len(accepted),
                                   "exact": quarantine_ok},
        "dataset_gates": {"correct": sum(gate_cases), "total": len(gate_cases)},
        "schema_compatibility": {"correct": schema_ok, "total": len(schema_cases)},
        "demo_canary_decisions": decisions,
        "demo_verify_ok": demo["verify"]["ok"],
        "store_tamper_detected": tamper_detected,
    }



def model_kinds_eval():
    """Core-AI checks: nonlinear kinds vs linear on an interaction rule a
    linear model cannot represent; calibration/fairness known answers;
    predict path + artifact-tamper refusal through the real pipeline.
    All data synthetic, seed fixed, labeled as such."""
    import math, os, tempfile
    from model_registry import (GateError, calibration_report, evaluate,
                                fairness_slice_eval, predict_file,
                                train_model)
    from model_registry.cli import DEMO_SCHEMA
    from model_registry.store import empty_state
    from model_registry import train_and_register, approve, promote
    rng = random.Random(123)
    def gen(n, prefix):
        rows = []
        for i in range(n):
            x1, x2 = rng.gauss(0, 1.5), rng.gauss(0, 1.5)
            p = 1.0 / (1.0 + math.exp(-2.2 * x1 * x2))  # interaction only
            rows.append({"id": f"{prefix}-{i}", "x1": round(x1, 6),
                         "x2": round(x2, 6),
                         "label": 1 if rng.random() < p else 0})
        return rows
    train, test = gen(900, "tr"), gen(500, "te")
    kinds = {}
    for kind in ("logistic_regression", "mlp", "gradient_boosting"):
        m = evaluate(train_model(kind, train, ["x1", "x2"]), test)
        kinds[kind] = {k: round(m[k], 4) for k in
                       ("accuracy", "auc", "log_loss", "brier", "ece")}
    advantage = all(kinds[k]["accuracy"]
                    > kinds["logistic_regression"]["accuracy"] + 0.15
                    for k in ("mlp", "gradient_boosting"))
    # Calibration known answers: perfect / coin-flip / overconfident.
    cal_cases = [
        (calibration_report([0.0, 1.0], [0, 1]), 0.0, 0.0),
        (calibration_report([0.5, 0.5], [0, 1]), 0.25, 0.0),
        (calibration_report([0.9] * 10, [1] * 5 + [0] * 5), 0.41, 0.4),
    ]
    cal_ok = sum(abs(r["brier"] - b) < 1e-9 and abs(r["ece"] - e) < 1e-9
                 for r, b, e in cal_cases)
    # Fairness known answer: stub predicts by slice sign -> disparity 1.0;
    # tiny slice with no positives -> flagged, TPR undefined (None).
    class Stub:
        def predict_proba(self, row):
            return 0.9 if row["x1"] > 0 else 0.1
    rows = ([{"id": f"a{i}", "x1": -1.0, "x2": 0.0, "label": i % 2}
             for i in range(40)]
            + [{"id": f"b{i}", "x1": 1.0, "x2": 0.0, "label": i % 2}
               for i in range(40)])
    fair = fairness_slice_eval(Stub(), rows, "x1", split_value=0.0)
    tiny = fairness_slice_eval(
        Stub(), [{"id": "a0", "x1": -1.0, "x2": 0.0, "label": 0}] + rows[40:],
        "x1", split_value=0.0)
    fair_ok = int(abs(fair["disparities"]["demographic_parity_difference"]
                      - 1.0) < 1e-9) \
        + int(tiny["insufficient_data"]
              and tiny["slices"]["x1<=0.0"]["tpr"] is None)
    # Predict through the pipeline: register MLP, promote, score a file,
    # then tamper with the artifact and require refusal.
    tmp = tempfile.mkdtemp()
    def write_csv(path, data, fields):
        with open(path, "w") as fh:
            fh.write(",".join(fields) + "\n")
            for r in data:
                fh.write(",".join(str(r[f]) for f in fields) + "\n")
        return path
    lin_rng = random.Random(42)
    lin = []
    for i in range(700):
        x1, x2 = lin_rng.gauss(0, 1.5), lin_rng.gauss(0, 1.5)
        p = 1.0 / (1.0 + math.exp(-(1.9 * x1 + 1.4 * x2 - 0.3)))
        lin.append({"id": f"v-{i}", "x1": round(x1, 6), "x2": round(x2, 6),
                    "label": 1 if lin_rng.random() < p else 0})
    state = empty_state()
    train_and_register(state, tmp, "m", "1",
                       write_csv(os.path.join(tmp, "train.csv"), lin,
                                 ("id", "x1", "x2", "label")),
                       DEMO_SCHEMA, model_kind="mlp",
                       model_params={"epochs": 150})
    approve(state, "m", "1", "reviewer"); promote(state, "m", "1")
    new_path = write_csv(os.path.join(tmp, "new.csv"),
                         [{"id": f"p{i}", "x1": 0.1 * i, "x2": 0.0}
                          for i in range(20)], ("id", "x1", "x2"))
    scored = predict_file(state, tmp, "m", new_path)
    with open(os.path.join(tmp, "artifacts", "m-1.json"), "ab") as fh:
        fh.write(b" ")
    try:
        predict_file(state, tmp, "m", new_path)
        tamper_refused = False
    except GateError:
        tamper_refused = True
    return {
        "model_kinds_interaction_synthetic": kinds,
        "nonlinear_advantage_over_linear": advantage,
        "calibration_known_answers": {"correct": cal_ok,
                                      "total": len(cal_cases)},
        "fairness_known_answers": {"correct": fair_ok, "total": 2},
        "predict_offline": {"rows_scored": len(scored["predictions"]),
                            "model_kind": scored["model_kind"],
                            "artifact_tamper_refused": tamper_refused},
    }

if __name__=="__main__": main()
