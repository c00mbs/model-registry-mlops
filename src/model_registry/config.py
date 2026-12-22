import json
DEFAULTS={"eval_thresholds":{"accuracy":0.80},"drift":{"psi_threshold":0.20,"ks_threshold":0.20},"canary":{"traffic_percent":10,"max_regression":0.02}}
def validate_config(cfg):
    if not isinstance(cfg,dict): raise ValueError("config must be an object")
    for section in DEFAULTS:
        if section not in cfg: raise ValueError(f"missing config section: {section}")
    for k,v in cfg["eval_thresholds"].items():
        if not isinstance(v,(int,float)) or not 0<=v<=1: raise ValueError(f"eval threshold {k} must be in [0,1]")
    for k in ("psi_threshold","ks_threshold"):
        v=cfg["drift"].get(k)
        if not isinstance(v,(int,float)) or v<=0: raise ValueError(f"drift.{k} must be positive")
    tp=cfg["canary"].get("traffic_percent")
    if not isinstance(tp,(int,float)) or not 0<tp<=100: raise ValueError("canary.traffic_percent must be in (0,100]")
    mr=cfg["canary"].get("max_regression")
    if not isinstance(mr,(int,float)) or mr<0: raise ValueError("canary.max_regression must be >= 0")
    return cfg
def load_config(path=None):
    if path is None: return validate_config(json.loads(json.dumps(DEFAULTS)))
    with open(path,encoding="utf-8") as f: return validate_config(json.load(f))
