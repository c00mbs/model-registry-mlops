import json, os, sys, tempfile, unittest
sys.path.insert(0, "src")
from model_registry import (FeatureSchema, FileStore, GateError, LogisticModel,
                            StoreError, approve, canary_evaluate, evaluate,
                            ingest_file, promote, rollback, split_holdout,
                            train_and_register)
from model_registry.cli import DEMO_SCHEMA, run_demo
from model_registry.pipeline import production_record
from model_registry.store import empty_state


def write(path, text):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    return path


class SchemaTests(unittest.TestCase):
    def test_fingerprint_changes_with_contract(self):
        a = FeatureSchema("s", "1", [{"name": "x", "type": "float"}])
        b = FeatureSchema("s", "1", [{"name": "x", "type": "int"}])
        self.assertNotEqual(a.fingerprint, b.fingerprint)
        self.assertEqual(a.fingerprint,
                         FeatureSchema.from_dict(a.to_dict()).fingerprint)

    def test_breaking_vs_compatible_changes(self):
        base = FeatureSchema("s", "1", [{"name": "x", "type": "float",
                                         "min": -1, "max": 1}])
        added = FeatureSchema("s", "2", [{"name": "x", "type": "float",
                                          "min": -1, "max": 1},
                                         {"name": "y", "type": "float"}])
        self.assertFalse(base.compatibility(added)["is_breaking"])
        removed = FeatureSchema("s", "2", [{"name": "y", "type": "float"}])
        self.assertTrue(base.compatibility(removed)["is_breaking"])
        narrowed = FeatureSchema("s", "2", [{"name": "x", "type": "float",
                                             "min": 0, "max": 1}])
        self.assertTrue(base.compatibility(narrowed)["is_breaking"])
        retyped = FeatureSchema("s", "2", [{"name": "x", "type": "int",
                                            "min": -1, "max": 1}])
        self.assertTrue(base.compatibility(retyped)["is_breaking"])


class IngestionTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()

    def test_adversarial_rows_quarantined_with_reasons(self):
        rows = [{"id": f"r{i}", "x1": 0.1 * i, "x2": -0.1 * i, "label": i % 2}
                for i in range(60)]
        rows += [
            {"id": "nan", "x1": "NaN", "x2": 0, "label": 1},
            {"id": "inf", "x1": 0, "x2": "1e999", "label": 0},
            {"id": "bool", "x1": True, "x2": 0, "label": 1},
            {"id": "r0", "x1": 0, "x2": 0, "label": 0},
            {"id": "missing", "x1": 0, "label": 1},
            {"id": "extra", "x1": 0, "x2": 0, "label": 1, "zzz": 1},
            {"id": "label2", "x1": 0, "x2": 0, "label": 2},
            {"id": "range", "x1": 999, "x2": 0, "label": 1},
            {"id": "text", "x1": "hi", "x2": 0, "label": 0},
            {"id": "", "x1": 0, "x2": 0, "label": 0},
        ]
        path = write(os.path.join(self.dir, "adv.jsonl"),
                     "\n".join(json.dumps(r) for r in rows) + "\n{broken\n")
        accepted, report = ingest_file(path, DEMO_SCHEMA)
        self.assertEqual(len(accepted), 60)
        self.assertEqual(report["rows_quarantined"], 11)
        reasons = report["quarantine_reasons"]
        for expected in ("x1:non_finite", "x2:non_finite", "x1:boolean_not_numeric",
                         "duplicate_id", "missing_fields", "extra_fields",
                         "label:label_not_binary", "x1:above_max",
                         "x1:not_numeric", "missing_id", "parse_error"):
            self.assertIn(expected, reasons, expected)

    def test_csv_ingestion_and_hash(self):
        path = write(os.path.join(self.dir, "d.csv"),
                     "id,x1,x2,label\n" + "\n".join(
                         f"r{i},{i/10},{-i/10},{i%2}" for i in range(60)) + "\n")
        accepted, report = ingest_file(path, DEMO_SCHEMA)
        self.assertEqual(len(accepted), 60)
        self.assertEqual(len(report["sha256"]), 64)

    def test_dataset_gates_catch_leakage_collapse_duplicates(self):
        leak = [{"id": str(i), "x1": float(i % 2), "x2": i / 100, "label": i % 2}
                for i in range(100)]
        path = write(os.path.join(self.dir, "leak.jsonl"),
                     "\n".join(json.dumps(r) for r in leak))
        _, report = ingest_file(path, DEMO_SCHEMA)
        failed = {g["gate"] for g in report["dataset_gates"] if not g["passed"]}
        self.assertIn("label_leakage:x1", failed)

        collapsed = [{"id": str(i), "x1": i / 100, "x2": 1.0, "label": 1}
                     for i in range(100)]
        path = write(os.path.join(self.dir, "c.jsonl"),
                     "\n".join(json.dumps(r) for r in collapsed))
        _, report = ingest_file(path, DEMO_SCHEMA)
        failed = {g["gate"] for g in report["dataset_gates"] if not g["passed"]}
        self.assertIn("class_balance", failed)
        self.assertIn("constant_feature:x2", failed)


class ModelTests(unittest.TestCase):
    def test_deterministic_training_and_metrics(self):
        rows = [{"id": str(i), "x1": (i % 20) - 10, "x2": (i % 7) - 3,
                 "label": 1 if (i % 20) - 10 + (i % 7) - 3 > 0 else 0}
                for i in range(400)]
        a = LogisticModel.train(rows, ["x1", "x2"])
        b = LogisticModel.train(rows, ["x1", "x2"])
        self.assertEqual(a.artifact_sha256, b.artifact_sha256)
        metrics = evaluate(a, rows)
        self.assertGreater(metrics["accuracy"], 0.9)
        self.assertGreater(metrics["auc"], 0.9)
        train, holdout = split_holdout(rows)
        self.assertEqual(len(train) + len(holdout), len(rows))
        self.assertFalse({r["id"] for r in train} & {r["id"] for r in holdout})


class StoreTests(unittest.TestCase):
    def test_atomic_save_load_verify_and_tamper_detection(self):
        path = os.path.join(tempfile.mkdtemp(), "registry.json")
        store = FileStore(path)
        with store:
            state = store.load()
            state["models"]["m:1"] = {"state": "production"}
            store.save(state)
            self.assertTrue(store.verify()["ok"])
            with open(path, encoding="utf-8") as fh:
                envelope = json.load(fh)
            envelope["payload"]["models"]["m:1"]["state"] = "staging"
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(envelope, fh)
            with self.assertRaises(StoreError):
                store.load()

    def test_lock_excludes_second_writer(self):
        path = os.path.join(tempfile.mkdtemp(), "registry.json")
        first, second = FileStore(path), FileStore(path)
        with first:
            with self.assertRaises(StoreError):
                second.acquire()


class DemoEndToEndTests(unittest.TestCase):
    def test_demo_loop_decisions_and_persistence(self):
        workdir = tempfile.mkdtemp()
        report = run_demo(workdir)
        decisions = [s["result"].get("decision") for s in report["stages"]
                     if isinstance(s["result"], dict) and "decision" in s["result"]]
        self.assertEqual(decisions, ["rollback", "promote"])
        blocked = [s for s in report["stages"]
                   if s["stage"] == "train_leakage_blocked"][0]
        self.assertEqual(blocked["result"]["status"], "blocked")
        self.assertTrue(report["verify"]["ok"])
        # State really is on disk: a fresh store sees the rolled-back prod.
        state = FileStore(os.path.join(workdir, "registry.json")).load()
        self.assertEqual(production_record(state, "demo-model")["version"], "1.0.0")
        self.assertTrue(os.path.exists(os.path.join(workdir, "report.md")))

    def test_promotion_schema_gate_and_rollback_gates(self):
        workdir = tempfile.mkdtemp()
        run_demo(workdir)
        state = FileStore(os.path.join(workdir, "registry.json")).load()
        # Poisoned 2.0.0 is staging+approved: rollback gate checks pass on
        # paper (its holdout lied), which is exactly why canary exists.
        self.assertEqual(state["models"]["demo-model:2.0.0"]["state"], "staging")
        with self.assertRaises(GateError):
            rollback(state, "demo-model", "1.0.0")  # already production


if __name__ == "__main__":
    unittest.main()
