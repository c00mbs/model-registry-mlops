"""Operational pipeline over the file-backed store.

Stages, each persisted before the next begins (state is reloaded from disk
between stages in the demo, proving nothing lives only in memory):

1. ``train_and_register`` — ingest a data file (quarantine + dataset gates),
   deterministic holdout split, train, evaluate on holdout, write the model
   artifact file, register the version in ``staging`` with full lineage:
   dataset hash -> run -> model version -> artifact hash, plus the schema
   fingerprint the model was trained under.
2. ``canary_evaluate`` — score production and canary on the same labeled
   traffic file (shadow scoring for both; deterministic hash-bucket counts
   for the served split), check per-feature drift of the traffic against
   the production model's training reference, and decide: promote, hold
   (too little data), or roll back (regression or major drift). A rollback
   decision leaves production untouched and records why.
3. ``promote`` / ``rollback`` — gated state transitions on persisted state:
   eval thresholds, recorded approval, and schema compatibility against
   the incumbent production model. Rollback bypasses staging order only,
   never the eval/approval/schema gates.
"""
import hashlib, json, os

from .analysis import calibration_report, fairness_slice_eval
from .drift import DriftDetector
from .ingestion import ingest_file, gates_passed
from .model import evaluate, model_from_dict, split_holdout, train_model
from .registry import GateError
from .schema import FeatureSchema
from .store import audit_record, lineage_edge

DEFAULT_THRESHOLDS = {"accuracy": 0.80}
REFERENCE_SAMPLE_CAP = 1000


def _key(name, version):
    return f"{name}:{version}"


def _artifact_path(workdir, name, version):
    return os.path.join(workdir, "artifacts", f"{name}-{version}.json")


def load_artifact(workdir, record):
    path = _artifact_path(workdir, record["name"], record["version"])
    with open(path, "rb") as fh:
        raw = fh.read()
    if hashlib.sha256(raw).hexdigest() != record["artifact_file_sha256"]:
        raise GateError(f"artifact file for {_key(record['name'], record['version'])} "
                        "does not match its recorded hash; refusing to score with it")
    return json.loads(raw)


def production_record(state, name):
    for record in state["models"].values():
        if record["name"] == name and record["state"] == "production":
            return record
    return None


def train_and_register(state, workdir, name, version, data_path, schema,
                       thresholds=None, parent_version=None, actor="pipeline",
                       model_kind="logistic_regression", model_params=None,
                       slice_feature=None):
    """Train any registered model kind and register it with lineage,
    holdout metrics (incl. calibration), a reliability table, and a
    fairness-slice evaluation on the holdout (split on ``slice_feature``,
    defaulting to the first schema feature)."""
    thresholds = thresholds or DEFAULT_THRESHOLDS
    key = _key(name, version)
    if key in state["models"]:
        raise GateError(f"duplicate model version {key}")
    rows, report = ingest_file(data_path, schema, labeled=True)
    run_id = "run-" + hashlib.sha256(
        f"{key}|{report['sha256']}|{schema.fingerprint}".encode()).hexdigest()[:16]
    audit_record(state, actor, "data.ingest", key,
                 {"dataset_sha256": report["sha256"],
                  "accepted": report["rows_accepted"],
                  "quarantined": report["rows_quarantined"]})
    if not gates_passed(report["dataset_gates"]):
        failed = [g["gate"] for g in report["dataset_gates"] if not g["passed"]]
        audit_record(state, actor, "train.blocked", key, {"failed_gates": failed})
        return {"status": "blocked", "model": key, "failed_gates": failed,
                "ingestion": report}
    if slice_feature is not None and slice_feature not in schema.feature_names:
        raise GateError(f"slice feature {slice_feature!r} not in schema "
                        f"features {schema.feature_names}")
    train_rows, holdout_rows = split_holdout(rows)
    model = train_model(model_kind, train_rows, schema.feature_names,
                        label_field=schema.label_field, params=model_params)
    metrics = evaluate(model, holdout_rows, label_field=schema.label_field)
    calibration = calibration_report(
        [model.predict_proba(r) for r in holdout_rows],
        [r[schema.label_field] for r in holdout_rows])
    fairness = fairness_slice_eval(
        model, holdout_rows, slice_feature or schema.feature_names[0],
        label_field=schema.label_field)
    reference = {f: [row[f] for row in train_rows[:REFERENCE_SAMPLE_CAP]]
                 for f in schema.feature_names}
    artifact = {"model": model.to_dict(), "schema": schema.to_dict(),
                "reference_sample": reference,
                "lineage": {"dataset_sha256": report["sha256"],
                            "schema_fingerprint": schema.fingerprint,
                            "run_id": run_id, "parent_version": parent_version}}
    os.makedirs(os.path.join(workdir, "artifacts"), exist_ok=True)
    artifact_bytes = json.dumps(artifact, sort_keys=True, indent=2).encode()
    with open(_artifact_path(workdir, name, version), "wb") as fh:
        fh.write(artifact_bytes)
    record = {
        "name": name, "version": version, "state": "staging", "run_id": run_id,
        "model_kind": model.kind, "hyperparameters": model.hyperparameters,
        "metrics": metrics, "calibration": calibration, "fairness": fairness,
        "thresholds": thresholds, "approvals": [],
        "history": [["registered", actor], ["staging", actor]],
        "artifact_sha256": model.artifact_sha256,
        "artifact_file_sha256": hashlib.sha256(artifact_bytes).hexdigest(),
        "dataset_sha256": report["sha256"],
        "schema_fingerprint": schema.fingerprint, "schema": schema.to_dict(),
        "parent_version": parent_version,
        "ingestion": {k: report[k] for k in
                      ("rows_total", "rows_accepted", "rows_quarantined",
                       "quarantine_reasons")},
    }
    state["models"][key] = record
    state["runs"][run_id] = {"experiment": name, "model": key,
                             "dataset_sha256": report["sha256"],
                             "schema_fingerprint": schema.fingerprint,
                             "metrics": metrics, "status": "finished",
                             "parent_version": parent_version}
    lineage_edge(state, f"dataset:{report['sha256'][:16]}", f"run:{run_id}", "trained_on")
    lineage_edge(state, f"run:{run_id}", f"model:{key}", "produced")
    lineage_edge(state, f"model:{key}", f"artifact:{model.artifact_sha256[:16]}", "weights")
    if parent_version:
        lineage_edge(state, f"model:{_key(name, parent_version)}",
                     f"model:{key}", "parent_version")
    audit_record(state, actor, "model.register", key,
                 {"run_id": run_id, "model_kind": model.kind,
                  "holdout_accuracy": round(metrics["accuracy"], 6),
                  "holdout_ece": round(metrics["ece"], 6)})
    return {"status": "registered", "model": key, "run_id": run_id,
            "model_kind": model.kind, "metrics": metrics,
            "fairness_disparities": fairness["disparities"],
            "ingestion": report}


def _check_promotion_gates(state, record):
    for metric, threshold in record["thresholds"].items():
        value = record["metrics"].get(metric)
        if value is None or value < threshold:
            raise GateError(f"{metric}={value} below threshold {threshold}")
    if not record["approvals"]:
        raise GateError("production requires at least one recorded approval")
    incumbent = production_record(state, record["name"])
    if incumbent is not None and incumbent is not record:
        compat = FeatureSchema.from_dict(incumbent["schema"]).compatibility(
            FeatureSchema.from_dict(record["schema"]))
        if compat["is_breaking"]:
            raise GateError("breaking schema change vs production: "
                            + "; ".join(compat["breaking"]))


def approve(state, name, version, approver):
    if not approver:
        raise GateError("approver required")
    record = state["models"][_key(name, version)]
    if approver not in record["approvals"]:
        record["approvals"].append(approver)
    audit_record(state, approver, "model.approve", _key(name, version), {})
    return record


def promote(state, name, version, actor="pipeline"):
    record = state["models"][_key(name, version)]
    if record["state"] != "staging":
        raise GateError(f"promote requires staging, found {record['state']}")
    _check_promotion_gates(state, record)
    incumbent = production_record(state, name)
    if incumbent is not None:
        incumbent["state"] = "archived"
        incumbent["history"].append(["archived", "superseded"])
        audit_record(state, actor, "model.archive",
                     _key(name, incumbent["version"]), {"reason": "superseded"})
    record["state"] = "production"
    record["history"].append(["production", actor])
    audit_record(state, actor, "model.promote", _key(name, version),
                 {"superseded": incumbent["version"] if incumbent else None})
    return record


def rollback(state, name, to_version, actor="operator", reason="manual"):
    target = state["models"][_key(name, to_version)]
    if target["state"] == "production":
        raise GateError("rollback target already production")
    _check_promotion_gates(state, target)  # eval + approval + schema, no bypass
    current = production_record(state, name)
    if current is not None:
        current["state"] = "archived"
        current["history"].append(["archived", f"rollback:{reason}"])
    target["state"] = "production"
    target["history"].append(["production", f"rollback:{actor}"])
    audit_record(state, actor, "model.rollback", _key(name, to_version),
                 {"from": current["version"] if current else None, "reason": reason})
    return target


def canary_evaluate(state, workdir, name, canary_version, traffic_path, schema,
                    traffic_percent=10, max_regression=0.02, min_samples=100,
                    promote_on_pass=True, actor="pipeline"):
    """Score prod vs canary on one labeled traffic file; decide and persist."""
    canary = state["models"][_key(name, canary_version)]
    prod = production_record(state, name)
    if prod is None:
        raise GateError("canary requires an incumbent production model")
    if canary["state"] != "staging":
        raise GateError(f"canary candidate must be staging, found {canary['state']}")
    rows, report = ingest_file(traffic_path, schema, labeled=True)
    prod_artifact = load_artifact(workdir, prod)
    canary_artifact = load_artifact(workdir, canary)
    prod_model = model_from_dict(prod_artifact["model"])
    canary_model = model_from_dict(canary_artifact["model"])
    detector = DriftDetector()
    drift = {}
    for feature in schema.feature_names:
        drift[feature] = detector.check(
            prod_artifact["reference_sample"][feature],
            [row[feature] for row in rows]) if len(rows) >= 2 else None
    major_drift = [f for f, d in drift.items() if d and d["severity"] == "major"]
    served_canary = sum(
        1 for row in rows
        if int(hashlib.sha256(str(row["id"]).encode()).hexdigest()[:8], 16) % 100
        < traffic_percent)
    result = {"model": name, "production_version": prod["version"],
              "canary_version": canary_version, "traffic_percent": traffic_percent,
              "traffic": {k: report[k] for k in
                          ("rows_total", "rows_accepted", "rows_quarantined",
                           "quarantine_reasons")},
              "served": {"canary": served_canary,
                         "production": len(rows) - served_canary},
              "drift": {f: ({"psi": round(d["psi"], 6), "ks": round(d["ks"], 6),
                             "severity": d["severity"]} if d else None)
                        for f, d in drift.items()}}
    if len(rows) < min_samples:
        result.update(decision="hold",
                      reason=f"accepted traffic {len(rows)} < min_samples {min_samples}")
    else:
        prod_metrics = evaluate(prod_model, rows, label_field=schema.label_field)
        canary_metrics = evaluate(canary_model, rows, label_field=schema.label_field)
        regression = prod_metrics["accuracy"] - canary_metrics["accuracy"]
        result.update(production_metrics=prod_metrics, canary_metrics=canary_metrics,
                      regression=regression)
        if regression > max_regression:
            result.update(decision="rollback",
                          reason=f"canary accuracy regression {regression:.4f} "
                                 f"> max {max_regression}")
        elif major_drift:
            result.update(decision="rollback",
                          reason=f"major input drift on {major_drift}; "
                                 "holding production and rolling canary back")
        elif promote_on_pass:
            promote(state, name, canary_version, actor=actor)
            result.update(decision="promote",
                          reason="canary within regression limit, no major drift")
        else:
            result.update(decision="pass", reason="canary passed; promotion not requested")
    if result["decision"] == "rollback":
        canary["history"].append(["canary_rolled_back", actor])
    state["deployments"].append(
        {k: result[k] for k in ("model", "production_version", "canary_version",
                                "decision", "reason")})
    audit_record(state, actor, "canary.evaluate", _key(name, canary_version),
                 {"decision": result["decision"], "reason": result["reason"]})
    lineage_edge(state, f"model:{_key(name, canary_version)}",
                 f"deployment:{len(state['deployments'])}", result["decision"])
    return result


def resolve_record(state, name, version=None):
    """A specific version, or the current production version if omitted."""
    if version is not None:
        try:
            return state["models"][_key(name, version)]
        except KeyError:
            raise GateError(f"unknown model {_key(name, version)}") from None
    record = production_record(state, name)
    if record is None:
        raise GateError(f"no production version of {name!r} to predict with; "
                        "pass an explicit version")
    return record


def load_model_checked(workdir, record):
    """Load a model only if every recorded hash still matches: artifact
    file bytes, the model artifact inside it, and the schema fingerprint.
    Any mismatch refuses scoring — a swapped or edited artifact must never
    silently produce predictions under a trusted version name."""
    artifact = load_artifact(workdir, record)  # artifact-file hash check
    model = model_from_dict(artifact["model"])
    if model.artifact_sha256 != record["artifact_sha256"]:
        raise GateError(f"model artifact for {_key(record['name'], record['version'])} "
                        "does not match its recorded hash; refusing to score")
    schema = FeatureSchema.from_dict(artifact["schema"])
    if schema.fingerprint != record["schema_fingerprint"]:
        raise GateError("artifact schema fingerprint does not match the "
                        "registry record; refusing to score")
    return model, schema, artifact


def predict_file(state, workdir, name, data_path, version=None,
                 threshold=0.5, labeled=False, actor="pipeline"):
    """Offline batch inference: hash-check the artifact, ingest the input
    file against the model's own training schema (bad rows quarantined and
    reported, never scored), and return one prediction per accepted row.
    This is file-in/file-out scoring, not a serving endpoint."""
    if not 0.0 < threshold < 1.0:
        raise GateError("threshold must be in (0, 1)")
    record = resolve_record(state, name, version)
    model, schema, _ = load_model_checked(workdir, record)
    rows, report = ingest_file(data_path, schema, labeled=labeled)
    predictions = []
    for row in rows:
        prob = model.predict_proba(row)
        predictions.append({"id": row[schema.id_field],
                            "probability": prob,
                            "prediction": 1 if prob >= threshold else 0})
    audit_record(state, actor, "model.predict",
                 _key(record["name"], record["version"]),
                 {"input_sha256": report["sha256"],
                  "rows_scored": len(predictions),
                  "rows_quarantined": report["rows_quarantined"],
                  "threshold": threshold})
    return {"model": _key(record["name"], record["version"]),
            "model_kind": model.kind,
            "artifact_sha256": record["artifact_sha256"],
            "threshold": threshold, "predictions": predictions,
            "ingestion": {k: report[k] for k in
                          ("rows_total", "rows_accepted", "rows_quarantined",
                           "quarantine_reasons", "sha256")}}


def status(state):
    return {
        "models": {key: {"state": r["state"], "run_id": r["run_id"],
                         "model_kind": r.get("model_kind"),
                         "holdout_accuracy": r["metrics"].get("accuracy"),
                         "approvals": r["approvals"],
                         "dataset_sha256": r["dataset_sha256"],
                         "schema_fingerprint": r["schema_fingerprint"]}
                   for key, r in sorted(state["models"].items())},
        "deployments": state["deployments"],
        "lineage_edges": len(state["lineage"]),
        "audit_events": len(state["audit"]),
    }
