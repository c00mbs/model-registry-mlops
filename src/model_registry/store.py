"""File-backed registry store: atomic writes, checksum envelope, lineage.

State lives in one JSON file wrapped in a SHA-256 checksum envelope. Writes
go to a temp file in the same directory, fsync, then ``os.replace`` (atomic
on POSIX), keeping the previous good file as ``.bak``. A tampered or
truncated store fails verification loudly instead of loading half a state.
A lock file (``O_CREAT|O_EXCL``) makes concurrent writers fail fast rather
than interleave; this is single-host coordination, not distributed locking,
and the README says so.
"""
import hashlib, json, os


class StoreError(ValueError):
    pass


def _canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def empty_state():
    return {"models": {}, "runs": {}, "audit": [], "lineage": [],
            "deployments": [], "seq": 0}


class FileStore:
    def __init__(self, path):
        self.path = path
        self._lock_path = path + ".lock"

    # -- locking ---------------------------------------------------------
    def acquire(self):
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        try:
            fd = os.open(self._lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise StoreError(f"store is locked: {self._lock_path} "
                             "(another writer, or a crashed one; remove only "
                             "after confirming no writer is running)")
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        return self

    def release(self):
        try:
            os.unlink(self._lock_path)
        except FileNotFoundError:
            pass

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *exc):
        self.release()
        return False

    # -- load / save -----------------------------------------------------
    def load(self):
        if not os.path.exists(self.path):
            return empty_state()
        with open(self.path, encoding="utf-8") as fh:
            try:
                envelope = json.load(fh)
            except json.JSONDecodeError as exc:
                raise StoreError(f"store is not valid JSON: {exc}")
        payload = envelope.get("payload")
        expected = envelope.get("sha256")
        actual = hashlib.sha256(_canonical(payload).encode()).hexdigest()
        if payload is None or expected != actual:
            raise StoreError("store checksum mismatch: file is corrupt or "
                             "was modified outside the registry")
        return payload

    def save(self, state):
        envelope = {"format": "model-registry-store/1", "payload": state,
                    "sha256": hashlib.sha256(_canonical(state).encode()).hexdigest()}
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(envelope, fh, sort_keys=True, indent=2)
            fh.flush()
            os.fsync(fh.fileno())
        if os.path.exists(self.path):
            os.replace(self.path, self.path + ".bak")
        os.replace(tmp, self.path)
        return envelope["sha256"]

    def verify(self):
        """Checksum + audit hash-chain verification without mutating state."""
        state = self.load()
        prev = "0" * 64
        for event in state["audit"]:
            if event.get("prev_hash") != prev:
                return {"ok": False, "reason": f"audit chain broken at seq {event.get('seq')}"}
            body = {k: v for k, v in event.items() if k != "hash"}
            digest = hashlib.sha256(_canonical(body).encode()).hexdigest()
            if digest != event.get("hash"):
                return {"ok": False, "reason": f"audit event seq {event.get('seq')} hash mismatch"}
            prev = event["hash"]
        return {"ok": True, "audit_events": len(state["audit"]),
                "models": len(state["models"]), "runs": len(state["runs"]),
                "lineage_edges": len(state["lineage"])}


def audit_record(state, actor, action, subject, detail=None):
    """Append a hash-chained audit event using a logical sequence number.

    Logical time (seq) instead of wall-clock keeps demo/eval output
    byte-identical across repeated runs; real deployments would add a
    timestamp field alongside, which the chain covers the same way.
    """
    state["seq"] += 1
    prev = state["audit"][-1]["hash"] if state["audit"] else "0" * 64
    event = {"seq": state["seq"], "actor": actor, "action": action,
             "subject": subject, "detail": detail or {}, "prev_hash": prev}
    event["hash"] = hashlib.sha256(_canonical(event).encode()).hexdigest()
    state["audit"].append(event)
    return event


def lineage_edge(state, source, target, relation, detail=None):
    edge = {"from": source, "to": target, "relation": relation,
            "detail": detail or {}}
    if edge not in state["lineage"]:  # idempotent re-runs don't duplicate edges
        state["lineage"].append(edge)
    return edge
