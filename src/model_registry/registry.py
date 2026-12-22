from dataclasses import dataclass, field
class GateError(Exception): pass
STATES=("registered","staging","production","archived")
ALLOWED={"registered":{"staging","archived"},"staging":{"production","archived","registered"},"production":{"archived","staging"},"archived":set()}
@dataclass
class ModelVersion:
    name:str; version:str; run_id:str; metrics:dict; state:str="registered"; approvals:list=field(default_factory=list); history:list=field(default_factory=list)
class ModelRegistry:
    """Lifecycle state machine with eval-threshold and human-approval policy gates."""
    def __init__(self,eval_thresholds=None,audit=None):
        self.thresholds=dict(eval_thresholds or {"accuracy":0.80}); self.audit=audit; self._models={}
    def register(self,name,version,run_id,metrics):
        key=(name,version)
        if key in self._models: raise ValueError(f"duplicate model {name}:{version}")
        if not name or not version or not run_id: raise ValueError("name, version, run_id required")
        mv=ModelVersion(name,version,run_id,dict(metrics)); mv.history.append(("registered","system")); self._models[key]=mv
        if self.audit: self.audit.record("registry","model.register",f"{name}:{version}",{"run_id":run_id})
        return mv
    def get(self,name,version):
        if (name,version) not in self._models: raise KeyError(f"{name}:{version}")
        return self._models[(name,version)]
    def approve(self,name,version,approver):
        if not approver: raise GateError("approver required")
        mv=self.get(name,version)
        if approver not in mv.approvals: mv.approvals.append(approver)
        if self.audit: self.audit.record(approver,"model.approve",f"{name}:{version}",{})
        return mv
    def _check_thresholds(self,mv):
        for metric,threshold in self.thresholds.items():
            if metric not in mv.metrics: raise GateError(f"missing required metric {metric}")
            if mv.metrics[metric] < threshold: raise GateError(f"{metric}={mv.metrics[metric]} below threshold {threshold}")
    def transition(self,name,version,target,actor="system"):
        mv=self.get(name,version)
        if target not in STATES: raise GateError(f"unknown state {target}")
        if target not in ALLOWED[mv.state]: raise GateError(f"transition {mv.state}->{target} not allowed")
        if target in ("staging","production"): self._check_thresholds(mv)
        if target=="production":
            if mv.state!="staging": raise GateError("production requires staging first")
            if not mv.approvals: raise GateError("production requires at least one approval")
            for other in self._models.values():
                if other.name==name and other.state=="production" and other is not mv:
                    other.state="archived"; other.history.append(("archived","superseded"))
                    if self.audit: self.audit.record(actor,"model.archive",f"{other.name}:{other.version}",{"reason":"superseded"})
        mv.state=target; mv.history.append((target,actor))
        if self.audit: self.audit.record(actor,"model.transition",f"{name}:{version}",{"to":target})
        return mv
    def production(self,name):
        for mv in self._models.values():
            if mv.name==name and mv.state=="production": return mv
        return None
    def rollback(self,name,to_version,actor="system"):
        """Roll production back to a previously archived/staging version that passes gates."""
        target=self.get(name,to_version)
        if target.state=="production": raise GateError("target already production")
        self._check_thresholds(target)
        if not target.approvals: raise GateError("rollback target requires approval")
        current=self.production(name)
        # Direct restore bypasses staging order but not eval/approval gates; recorded in history/audit.
        if current: current.state="archived"; current.history.append(("archived","rollback"))
        target.state="production"; target.history.append(("production",f"rollback:{actor}"))
        if self.audit: self.audit.record(actor,"model.rollback",f"{name}:{to_version}",{"from":current.version if current else None})
        return target
    def list_models(self,name=None):
        return [m for m in self._models.values() if name is None or m.name==name]
