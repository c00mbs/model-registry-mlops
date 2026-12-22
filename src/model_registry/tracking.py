import hashlib, json, time, uuid
from dataclasses import dataclass, field
@dataclass
class Run:
    run_id:str; experiment:str; params:dict=field(default_factory=dict); metrics:dict=field(default_factory=dict)
    artifacts:dict=field(default_factory=dict); parent_run_id:str|None=None; status:str="running"
    created_at:float=field(default_factory=time.time); finished_at:float|None=None
    def lineage(self): return {"run_id":self.run_id,"parent_run_id":self.parent_run_id,"experiment":self.experiment}
class ExperimentTracker:
    """In-memory experiment tracking with content-hashed artifacts and parent lineage."""
    def __init__(self,audit=None): self._runs={}; self.audit=audit
    def create_run(self,experiment,parent_run_id=None,run_id=None):
        if not experiment: raise ValueError("experiment required")
        if parent_run_id and parent_run_id not in self._runs: raise KeyError(f"unknown parent run {parent_run_id}")
        rid=run_id or uuid.uuid4().hex[:16]
        if rid in self._runs: raise ValueError(f"duplicate run {rid}")
        run=Run(rid,experiment,parent_run_id=parent_run_id); self._runs[rid]=run
        if self.audit: self.audit.record("tracker","run.create",rid,{"experiment":experiment,"parent":parent_run_id})
        return run
    def _run(self,rid):
        if rid not in self._runs: raise KeyError(f"unknown run {rid}")
        r=self._runs[rid]
        if r.status!="running": raise ValueError(f"run {rid} is {r.status}, not running")
        return r
    def log_param(self,rid,key,value):
        r=self._run(rid)
        if key in r.params and r.params[key]!=value: raise ValueError(f"param {key} already set differently")
        r.params[key]=value; return r
    def log_metric(self,rid,key,value,step=None):
        r=self._run(rid)
        if not isinstance(value,(int,float)): raise ValueError("metric value must be numeric")
        r.metrics.setdefault(key,[]).append({"value":float(value),"step":step}); return r
    def log_artifact(self,rid,name,content):
        r=self._run(rid)
        data=content.encode() if isinstance(content,str) else bytes(content)
        digest=hashlib.sha256(data).hexdigest()
        r.artifacts[name]={"sha256":digest,"bytes":len(data)}; return digest
    def finish(self,rid,status="finished"):
        r=self._run(rid)
        if status not in ("finished","failed"): raise ValueError("status must be finished or failed")
        r.status=status; r.finished_at=time.time()
        if self.audit: self.audit.record("tracker","run.finish",rid,{"status":status})
        return r
    def get(self,rid):
        if rid not in self._runs: raise KeyError(rid)
        return self._runs[rid]
    def best_run(self,experiment,metric,higher_is_better=True):
        cands=[r for r in self._runs.values() if r.experiment==experiment and metric in r.metrics]
        if not cands: return None
        key=lambda r:r.metrics[metric][-1]["value"]
        return (max if higher_is_better else min)(cands,key=key)
    def ancestry(self,rid):
        chain=[]; cur=self.get(rid)
        while cur: chain.append(cur.run_id); cur=self._runs.get(cur.parent_run_id) if cur.parent_run_id else None
        return list(reversed(chain))
    def export_json(self):
        return json.dumps({rid:{"experiment":r.experiment,"params":r.params,"metrics":r.metrics,"artifacts":r.artifacts,"parent_run_id":r.parent_run_id,"status":r.status} for rid,r in self._runs.items()},sort_keys=True,indent=2)
