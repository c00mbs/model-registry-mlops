import math
def _validate(xs,name):
    xs=list(xs)
    if len(xs)<2: raise ValueError(f"{name} needs at least 2 values")
    if any(not isinstance(x,(int,float)) or math.isnan(x) or math.isinf(x) for x in xs): raise ValueError(f"{name} must be finite numbers")
    return [float(x) for x in xs]
def population_stability_index(expected,actual,bins=10):
    """PSI from scratch using quantile bins of the expected sample. 0 = identical shape."""
    e=_validate(expected,"expected"); a=_validate(actual,"actual")
    if bins<2: raise ValueError("bins must be >=2")
    s=sorted(e); edges=[]
    for i in range(1,bins):
        idx=min(len(s)-1,int(i*len(s)/bins)); edge=s[idx]
        if not edges or edge>edges[-1]: edges.append(edge)
    def props(xs):
        counts=[0]*(len(edges)+1)
        for x in xs:
            b=0
            while b<len(edges) and x>edges[b]: b+=1
            counts[b]+=1
        return [(c+0.5)/(len(xs)+0.5*len(counts)) for c in counts]  # smoothing avoids log(0)
    pe,pa=props(e),props(a)
    return sum((pa[i]-pe[i])*math.log(pa[i]/pe[i]) for i in range(len(pe)))
def ks_statistic(sample_a,sample_b):
    """Two-sample Kolmogorov-Smirnov D statistic from scratch."""
    a=sorted(_validate(sample_a,"sample_a")); b=sorted(_validate(sample_b,"sample_b"))
    i=j=0; d=0.0; na,nb=len(a),len(b)
    # Walk merged sorted values, updating empirical CDFs at each distinct value.
    values=sorted(set(a+b))
    for v in values:
        while i<na and a[i]<=v: i+=1
        while j<nb and b[j]<=v: j+=1
        d=max(d,abs(i/na-j/nb))
    return d
def ks_critical_value(n,m,alpha=0.05):
    c={0.10:1.22,0.05:1.36,0.01:1.63}.get(alpha)
    if c is None: raise ValueError("alpha must be 0.10, 0.05, or 0.01")
    return c*math.sqrt((n+m)/(n*m))
class DriftDetector:
    def __init__(self,psi_threshold=0.20,ks_threshold=0.20):
        self.psi_threshold=psi_threshold; self.ks_threshold=ks_threshold
    def check(self,reference,current):
        psi=population_stability_index(reference,current); ks=ks_statistic(reference,current)
        drifted=psi>=self.psi_threshold or ks>=self.ks_threshold
        severity="major" if psi>=0.25 or ks>=0.30 else ("moderate" if drifted else "stable")
        return {"psi":psi,"ks":ks,"drifted":drifted,"severity":severity,
                "psi_threshold":self.psi_threshold,"ks_threshold":self.ks_threshold}
