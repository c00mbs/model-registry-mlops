import hashlib, json, time
class AuditLog:
    """Append-only in-memory audit log with a SHA-256 hash chain."""
    def __init__(self): self._events=[]
    def record(self, actor, action, subject, detail=None, timestamp=None):
        if not actor or not action or not subject: raise ValueError("actor, action, subject required")
        prev=self._events[-1]["hash"] if self._events else "0"*64
        event={"seq":len(self._events)+1,"timestamp":timestamp if timestamp is not None else time.time(),
               "actor":actor,"action":action,"subject":subject,"detail":detail or {},"prev_hash":prev}
        payload=json.dumps(event,sort_keys=True,separators=(",",":")).encode()
        event["hash"]=hashlib.sha256(payload).hexdigest(); self._events.append(event); return dict(event)
    def events(self): return [dict(e) for e in self._events]
    def verify(self):
        prev="0"*64
        for e in self._events:
            if e["prev_hash"]!=prev: return False
            body={k:v for k,v in e.items() if k!="hash"}
            if hashlib.sha256(json.dumps(body,sort_keys=True,separators=(",",":")).encode()).hexdigest()!=e["hash"]: return False
            prev=e["hash"]
        return True
