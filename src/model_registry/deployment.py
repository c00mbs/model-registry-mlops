import hashlib
class DeploymentSimulator:
    """Deterministic shadow/canary simulator. It routes no real traffic and serves no model."""
    def __init__(self,registry,model_name,canary_version,traffic_percent=10,max_regression=0.02,audit=None):
        if not 0<traffic_percent<=100: raise ValueError("traffic_percent in (0,100]")
        self.registry=registry; self.model_name=model_name; self.canary_version=canary_version
        self.traffic_percent=traffic_percent; self.max_regression=max_regression; self.audit=audit
        self.mode="shadow"; self.rolled_back=False; self.observations=[]
    def route(self,request_id):
        """Stable hash bucketing: same request id always routes the same way."""
        bucket=int(hashlib.sha256(str(request_id).encode()).hexdigest()[:8],16)%100
        if self.mode=="shadow": return "production"  # shadow scores silently, never serves
        if self.rolled_back: return "production"
        return "canary" if bucket < self.traffic_percent else "production"
    def shadow_score(self,request_id):
        return {"request_id":request_id,"served":"production","shadow_version":self.canary_version}
    def start_canary(self):
        if self.rolled_back: raise ValueError("cannot restart canary after rollback in same simulator")
        self.mode="canary"
        if self.audit: self.audit.record("deployment","canary.start",self.model_name,{"version":self.canary_version,"traffic_percent":self.traffic_percent})
        return self.mode
    def observe(self,production_metric,canary_metric,higher_is_better=True):
        regression=(production_metric-canary_metric) if higher_is_better else (canary_metric-production_metric)
        obs={"production":production_metric,"canary":canary_metric,"regression":regression}
        self.observations.append(obs)
        if self.mode=="canary" and regression>self.max_regression:
            self.rollback(reason=f"regression {regression:.4f} > {self.max_regression}")
            obs["action"]="rollback"
        else: obs["action"]="continue"
        return obs
    def rollback(self,reason="manual"):
        prod=self.registry.production(self.model_name)
        self.rolled_back=True; self.mode="rolled_back"
        if self.audit: self.audit.record("deployment","canary.rollback",self.model_name,{"reason":reason,"production_version":prod.version if prod else None})
        return {"rolled_back":True,"reason":reason,"serving_version":prod.version if prod else None}
    def promote(self,actor="system"):
        if self.rolled_back: raise ValueError("rolled-back canary cannot be promoted")
        if self.mode!="canary": raise ValueError("promote requires canary mode")
        mv=self.registry.transition(self.model_name,self.canary_version,"production",actor=actor)
        self.mode="promoted"; return mv
