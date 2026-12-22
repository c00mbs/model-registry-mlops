"""Command-line interface.

    python -m model_registry demo --workdir demo-out
    python -m model_registry ingest --file data.csv --schema schema.json
    python -m model_registry train --workdir demo-out --name m --version 1 \
        --file data.csv --schema schema.json --model-kind mlp
    python -m model_registry predict --workdir demo-out --model m \
        --file new.csv --out predictions.jsonl
    python -m model_registry model-card --workdir demo-out --model m --version 1
    python -m model_registry status --workdir demo-out
    python -m model_registry verify --workdir demo-out

``train`` registers any model kind (logistic_regression | mlp |
gradient_boosting) through the same gated pipeline; ``predict`` is offline
batch inference over a file with the artifact hash checked before scoring
— it is not a serving endpoint. ``model-card`` renders a card from the
persisted record (metrics, calibration, fairness slices, lineage).

The demo is end-to-end and file-backed: it writes synthetic labeled data
files, then runs ingest -> train -> register -> approve -> promote ->
poisoned-model canary (auto-rollback) -> clean-model canary (promote) ->
drifted-traffic alert -> gated rollback, reloading the store from disk
between every stage. All demo data is synthetic and labeled as such in
the report; no real model, traffic, or customer data is involved.
"""
import argparse, csv, hashlib, json, math, os, random, sys

from .drift import DriftDetector
from .ingestion import ingest_file
from .model import MODEL_KINDS
from .registry import GateError
from .model_card import generate_model_card
from .pipeline import (approve, canary_evaluate, load_artifact,
                       load_model_checked, predict_file, production_record,
                       promote, resolve_record, rollback, status,
                       train_and_register)
from .schema import FeatureSchema
from .store import FileStore, audit_record

DEMO_SCHEMA = FeatureSchema(
    "demo-features", "1",
    [{"name": "x1", "type": "float", "min": -8.0, "max": 8.0},
     {"name": "x2", "type": "float", "min": -8.0, "max": 8.0}])


def _gen_rows(rng, n, prefix, label_noise=0.05, flip_labels=False, x1_shift=0.0):
    rows = []
    for i in range(n):
        x1 = rng.gauss(x1_shift, 1.5)
        x2 = rng.gauss(0.0, 1.5)
        p = 1.0 / (1.0 + math.exp(-(1.9 * (x1 - x1_shift) + 1.4 * x2 - 0.3)))
        label = 1 if rng.random() < p else 0
        if rng.random() < label_noise:
            label = 1 - label
        if flip_labels:
            label = 1 - label
        rows.append({"id": f"{prefix}-{i}", "x1": round(x1, 6),
                     "x2": round(x2, 6), "label": label})
    return rows


def _write_csv(path, rows, fields=("id", "x1", "x2", "label")):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


def _round(obj):
    if isinstance(obj, float):
        return round(obj, 6)
    if isinstance(obj, dict):
        return {k: _round(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round(v) for v in obj]
    return obj


def run_demo(workdir, seed=42):
    os.makedirs(os.path.join(workdir, "data"), exist_ok=True)
    rng = random.Random(seed)
    data = os.path.join(workdir, "data")
    files = {
        "train_v1": os.path.join(data, "train_v1.csv"),
        "train_poisoned": os.path.join(data, "train_poisoned.csv"),
        "train_v2": os.path.join(data, "train_v2.csv"),
        "traffic_clean": os.path.join(data, "traffic_clean.csv"),
        "traffic_drifted": os.path.join(data, "traffic_drifted.csv"),
        "leakage": os.path.join(data, "leakage.csv"),
        "adversarial": os.path.join(data, "adversarial.jsonl"),
    }
    _write_csv(files["train_v1"], _gen_rows(rng, 700, "v1", label_noise=0.08))
    _write_csv(files["train_poisoned"],
               _gen_rows(rng, 700, "bad", label_noise=0.02, flip_labels=True))
    _write_csv(files["train_v2"], _gen_rows(rng, 1000, "v2", label_noise=0.03))
    traffic_rows = _gen_rows(rng, 500, "t", label_noise=0.03)
    _write_csv(files["traffic_clean"], traffic_rows)
    files["traffic_unlabeled"] = os.path.join(data, "traffic_unlabeled.csv")
    _write_csv(files["traffic_unlabeled"],
               [{k: r[k] for k in ("id", "x1", "x2")} for r in traffic_rows],
               fields=("id", "x1", "x2"))
    _write_csv(files["traffic_drifted"],
               _gen_rows(rng, 500, "d", label_noise=0.03, x1_shift=3.0))
    leak = _gen_rows(rng, 200, "leak", label_noise=0.0)
    for row in leak:
        row["x1"] = float(row["label"])  # feature IS the label: leakage gate
    _write_csv(files["leakage"], leak)
    good = _gen_rows(rng, 60, "adv", label_noise=0.03)
    bad_lines = [
        {"id": "adv-nan", "x1": "NaN", "x2": 0.1, "label": 1},
        {"id": "adv-inf", "x1": 0.1, "x2": "inf", "label": 0},
        {"id": "adv-bool", "x1": True, "x2": 0.1, "label": 1},
        {"id": good[0]["id"], "x1": 0.0, "x2": 0.0, "label": 0},  # duplicate id
        {"id": "adv-missing", "x1": 0.1, "label": 1},
        {"id": "adv-extra", "x1": 0.1, "x2": 0.2, "label": 1, "surprise": 1},
        {"id": "adv-label", "x1": 0.1, "x2": 0.2, "label": 2},
        {"id": "adv-range", "x1": 999.0, "x2": 0.2, "label": 1},
        {"id": "adv-text", "x1": "hello", "x2": 0.2, "label": 0},
    ]
    with open(files["adversarial"], "w", encoding="utf-8") as fh:
        for row in good + bad_lines:
            fh.write(json.dumps(row) + "\n")
        fh.write("{not json\n")

    store_path = os.path.join(workdir, "registry.json")
    if os.path.exists(store_path):
        os.unlink(store_path)  # demo is reproducible from scratch
    stages = []

    def stage(name, fn):
        """Each stage reloads state from disk, mutates, saves atomically."""
        store = FileStore(store_path)
        with store:
            state = store.load()
            result = fn(state)
            store.save(state)
        stages.append({"stage": name, "result": _round(result)})
        return result

    _, adv_report = ingest_file(files["adversarial"], DEMO_SCHEMA)
    stages.append({"stage": "ingest_adversarial_file",
                   "result": _round({k: adv_report[k] for k in
                                     ("rows_total", "rows_accepted",
                                      "rows_quarantined", "quarantine_reasons")})})
    stage("train_leakage_blocked", lambda s: {
        k: train_and_register(s, workdir, "demo-model", "9.9.9",
                              files["leakage"], DEMO_SCHEMA)[k]
        for k in ("status", "failed_gates")})
    stage("train_v1", lambda s: train_and_register(
        s, workdir, "demo-model", "1.0.0", files["train_v1"], DEMO_SCHEMA))
    stage("promote_v1", lambda s: (approve(s, "demo-model", "1.0.0", "reviewer"),
                                   {"production": promote(s, "demo-model", "1.0.0")["version"]})[1])
    stage("train_poisoned_v2", lambda s: train_and_register(
        s, workdir, "demo-model", "2.0.0", files["train_poisoned"], DEMO_SCHEMA,
        parent_version="1.0.0"))
    stage("canary_poisoned", lambda s: (
        approve(s, "demo-model", "2.0.0", "reviewer"),
        canary_evaluate(s, workdir, "demo-model", "2.0.0",
                        files["traffic_clean"], DEMO_SCHEMA))[1])
    stage("train_clean_v2", lambda s: train_and_register(
        s, workdir, "demo-model", "2.0.1", files["train_v2"], DEMO_SCHEMA,
        parent_version="1.0.0"))
    stage("canary_clean", lambda s: (
        approve(s, "demo-model", "2.0.1", "reviewer"),
        canary_evaluate(s, workdir, "demo-model", "2.0.1",
                        files["traffic_clean"], DEMO_SCHEMA))[1])

    def drift_then_rollback(state):
        prod = production_record(state, "demo-model")
        artifact = load_artifact(workdir, prod)
        rows, report = ingest_file(files["traffic_drifted"], DEMO_SCHEMA)
        detector = DriftDetector()
        drift = {f: detector.check(artifact["reference_sample"][f],
                                   [r[f] for r in rows])
                 for f in DEMO_SCHEMA.feature_names}
        major = [f for f, d in drift.items() if d["severity"] == "major"]
        audit_record(state, "monitor", "drift.alert", f"demo-model:{prod['version']}",
                     {"major_drift_features": major})
        rolled = rollback(state, "demo-model", "1.0.0", actor="operator",
                          reason="major input drift; restore last known-good "
                                 "while investigating (rollback does not fix drift)")
        return {"drift": {f: {"psi": d["psi"], "ks": d["ks"],
                              "severity": d["severity"]} for f, d in drift.items()},
                "major_drift_features": major,
                "production_after_rollback": rolled["version"]}

    stage("drift_alert_and_rollback", drift_then_rollback)

    def train_kind(version, kind):
        def fn(state):
            result = train_and_register(state, workdir, "demo-model", version,
                                        files["train_v2"], DEMO_SCHEMA,
                                        parent_version="1.0.0",
                                        model_kind=kind)
            return {k: result[k] for k in
                    ("status", "model", "model_kind", "metrics",
                     "fairness_disparities")}
        return fn

    stage("train_mlp", train_kind("3.0.0", "mlp"))
    stage("train_gradient_boosting", train_kind("3.1.0", "gradient_boosting"))

    def predict_production(state):
        result = predict_file(state, workdir, "demo-model",
                              files["traffic_unlabeled"])
        probs = [p["probability"] for p in result["predictions"]]
        return {"model": result["model"], "model_kind": result["model_kind"],
                "artifact_sha256": result["artifact_sha256"],
                "rows_scored": len(probs),
                "rows_quarantined": result["ingestion"]["rows_quarantined"],
                "predicted_positive": sum(p["prediction"]
                                          for p in result["predictions"]),
                "mean_probability": sum(probs) / len(probs) if probs else None}

    stage("predict_production_offline", predict_production)

    def write_cards(state):
        os.makedirs(os.path.join(workdir, "cards"), exist_ok=True)
        cards = {}
        for version in ("1.0.0", "3.0.0", "3.1.0"):
            record = resolve_record(state, "demo-model", version)
            _, _, artifact = load_model_checked(workdir, record)
            card = generate_model_card(record, artifact)
            path = os.path.join(workdir, "cards", f"demo-model-{version}.md")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(card)
            cards[version] = hashlib.sha256(card.encode()).hexdigest()
        return {"model_cards_sha256": cards}

    stage("model_cards", write_cards)
    final_state = FileStore(store_path).load()
    report = {"demo": "synthetic data only; no real model or traffic",
              "seed": seed, "stages": stages,
              "final_status": _round(status(final_state)),
              "lineage": final_state["lineage"],
              "verify": FileStore(store_path).verify()}
    with open(os.path.join(workdir, "report.json"), "w", encoding="utf-8") as fh:
        json.dump(_round(report), fh, indent=2, sort_keys=True)
    with open(os.path.join(workdir, "report.md"), "w", encoding="utf-8") as fh:
        fh.write(_demo_markdown(report))
    return report


def _demo_markdown(report):
    lines = ["# Demo report (synthetic data only)", "",
             f"Seed: {report['seed']}", ""]
    for stage in report["stages"]:
        lines.append(f"## {stage['stage']}")
        lines.append("```json")
        lines.append(json.dumps(stage["result"], indent=2, sort_keys=True)[:2000])
        lines.append("```")
    lines += ["## Final status", "```json",
              json.dumps(report["final_status"], indent=2, sort_keys=True),
              "```", f"Store verify: `{report['verify']}`", ""]
    return "\n".join(lines)


def main(argv=None):
    try:
        return _main(argv)
    except GateError as exc:
        print(json.dumps({"error": str(exc)}, indent=2, sort_keys=True),
              file=sys.stderr)
        return 1


def _main(argv=None):
    parser = argparse.ArgumentParser(prog="model_registry")
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="run the end-to-end synthetic demo")
    demo.add_argument("--workdir", default="demo-out")
    demo.add_argument("--seed", type=int, default=42)
    ing = sub.add_parser("ingest", help="validate a CSV/JSONL file against a schema")
    ing.add_argument("--file", required=True)
    ing.add_argument("--schema", required=True, help="schema JSON file")
    ing.add_argument("--unlabeled", action="store_true")
    tr = sub.add_parser("train", help="train + register a model version")
    tr.add_argument("--workdir", default="demo-out")
    tr.add_argument("--name", required=True)
    tr.add_argument("--version", required=True)
    tr.add_argument("--file", required=True)
    tr.add_argument("--schema", required=True)
    tr.add_argument("--model-kind", default="logistic_regression",
                    choices=sorted(MODEL_KINDS))
    tr.add_argument("--model-params", default=None,
                    help="JSON object of hyperparameters")
    tr.add_argument("--slice-feature", default=None,
                    help="feature for the fairness-slice holdout eval")
    tr.add_argument("--parent-version", default=None)
    tr.add_argument("--approve-by", default=None)
    tr.add_argument("--promote", action="store_true",
                    help="promote after training (gates still apply; "
                         "requires --approve-by)")
    pr = sub.add_parser("predict", help="offline batch inference over a file")
    pr.add_argument("--workdir", default="demo-out")
    pr.add_argument("--model", required=True)
    pr.add_argument("--version", default=None,
                    help="default: current production version")
    pr.add_argument("--file", required=True)
    pr.add_argument("--out", default=None,
                    help="write predictions as JSONL here; summary to stdout")
    pr.add_argument("--threshold", type=float, default=0.5)
    pr.add_argument("--labeled", action="store_true",
                    help="input file includes the label column")
    mc = sub.add_parser("model-card", help="render a model card from the record")
    mc.add_argument("--workdir", default="demo-out")
    mc.add_argument("--model", required=True)
    mc.add_argument("--version", default=None)
    mc.add_argument("--out", default=None)
    for name in ("status", "verify"):
        p = sub.add_parser(name)
        p.add_argument("--workdir", default="demo-out")
    args = parser.parse_args(argv)
    if args.command == "demo":
        report = run_demo(args.workdir, seed=args.seed)
        decisions = [s["result"].get("decision") for s in report["stages"]
                     if isinstance(s["result"], dict) and "decision" in s["result"]]
        print(json.dumps({"workdir": args.workdir, "canary_decisions": decisions,
                          "final_status": report["final_status"],
                          "verify": report["verify"]}, indent=2, sort_keys=True))
    elif args.command == "ingest":
        with open(args.schema, encoding="utf-8") as fh:
            schema = FeatureSchema.from_dict(json.load(fh))
        _, report = ingest_file(args.file, schema, labeled=not args.unlabeled)
        print(json.dumps(_round(report), indent=2, sort_keys=True))
    elif args.command == "train":
        with open(args.schema, encoding="utf-8") as fh:
            schema = FeatureSchema.from_dict(json.load(fh))
        params = json.loads(args.model_params) if args.model_params else None
        if params is not None and not isinstance(params, dict):
            parser.error("--model-params must be a JSON object")
        os.makedirs(args.workdir, exist_ok=True)
        store = FileStore(os.path.join(args.workdir, "registry.json"))
        with store:
            state = store.load()
            result = train_and_register(
                state, args.workdir, args.name, args.version, args.file,
                schema, parent_version=args.parent_version,
                model_kind=args.model_kind, model_params=params,
                slice_feature=args.slice_feature)
            if result["status"] == "registered" and args.approve_by:
                approve(state, args.name, args.version, args.approve_by)
                if args.promote:
                    try:
                        promote(state, args.name, args.version)
                        result["promoted"] = True
                    except GateError as exc:
                        # Registration + approval still persist; only the
                        # promotion was refused by the gates.
                        result["promoted"] = False
                        result["promote_error"] = str(exc)
            store.save(state)
        print(json.dumps(_round(result), indent=2, sort_keys=True))
        if result["status"] != "registered" or result.get("promote_error"):
            return 1
        return 0
    elif args.command == "predict":
        store = FileStore(os.path.join(args.workdir, "registry.json"))
        with store:
            state = store.load()
            result = predict_file(state, args.workdir, args.model, args.file,
                                  version=args.version,
                                  threshold=args.threshold,
                                  labeled=args.labeled)
            store.save(state)  # persist the predict audit event
        if args.out:
            with open(args.out, "w", encoding="utf-8") as fh:
                for pred in result["predictions"]:
                    fh.write(json.dumps(_round(pred), sort_keys=True) + "\n")
            summary = {k: result[k] for k in
                       ("model", "model_kind", "artifact_sha256", "threshold",
                        "ingestion")}
            summary["predictions_written"] = len(result["predictions"])
            summary["out"] = args.out
            print(json.dumps(_round(summary), indent=2, sort_keys=True))
        else:
            print(json.dumps(_round(result), indent=2, sort_keys=True))
    elif args.command == "model-card":
        state = FileStore(os.path.join(args.workdir, "registry.json")).load()
        record = resolve_record(state, args.model, args.version)
        _, _, artifact = load_model_checked(args.workdir, record)
        card = generate_model_card(record, artifact)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as fh:
                fh.write(card)
            print(json.dumps({"model": f"{args.model}:{record['version']}",
                              "out": args.out,
                              "sha256": hashlib.sha256(
                                  card.encode()).hexdigest()},
                             indent=2, sort_keys=True))
        else:
            print(card)
    elif args.command == "status":
        state = FileStore(os.path.join(args.workdir, "registry.json")).load()
        print(json.dumps(_round(status(state)), indent=2, sort_keys=True))
    elif args.command == "verify":
        result = FileStore(os.path.join(args.workdir, "registry.json")).verify()
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result["ok"] else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
