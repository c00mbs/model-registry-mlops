import contextlib, hashlib, io, json, math, os, random, sys, tempfile, unittest
sys.path.insert(0, "src")
from model_registry import (FeatureSchema, FileStore, GateError,
                            calibration_report, evaluate,
                            fairness_slice_eval, generate_model_card,
                            model_from_dict, predict_file, train_and_register,
                            train_model, approve, promote, canary_evaluate)
from model_registry.cli import DEMO_SCHEMA, main as cli_main
from model_registry.store import empty_state


def gen(rng, n, prefix, rule):
    rows = []
    for i in range(n):
        x1, x2 = rng.gauss(0, 1.5), rng.gauss(0, 1.5)
        p = 1.0 / (1.0 + math.exp(-rule(x1, x2)))
        rows.append({"id": f"{prefix}-{i}", "x1": round(x1, 6),
                     "x2": round(x2, 6),
                     "label": 1 if rng.random() < p else 0})
    return rows


def write_csv(path, rows, fields=("id", "x1", "x2", "label")):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(",".join(fields) + "\n")
        for r in rows:
            fh.write(",".join(str(r[f]) for f in fields) + "\n")
    return path


class NonlinearModelTests(unittest.TestCase):
    """Interaction rule p ~ sigmoid(2.2*x1*x2): a linear model cannot
    represent it, so MLP/GBM must measurably beat logistic regression —
    that gap is the evidence the nonlinear kinds are real, not renamed."""

    @classmethod
    def setUpClass(cls):
        rng = random.Random(42)
        cls.train = gen(rng, 900, "tr", lambda a, b: 2.2 * a * b)
        cls.test = gen(rng, 500, "te", lambda a, b: 2.2 * a * b)
        cls.models = {kind: train_model(kind, cls.train, ["x1", "x2"])
                      for kind in ("logistic_regression", "mlp",
                                   "gradient_boosting")}

    def test_nonlinear_kinds_beat_linear_on_interaction(self):
        acc = {k: evaluate(m, self.test)["accuracy"]
               for k, m in self.models.items()}
        self.assertLess(acc["logistic_regression"], 0.60)
        self.assertGreater(acc["mlp"], acc["logistic_regression"] + 0.15)
        self.assertGreater(acc["gradient_boosting"],
                           acc["logistic_regression"] + 0.15)

    def test_deterministic_and_roundtrip(self):
        for kind, model in self.models.items():
            again = train_model(kind, self.train, ["x1", "x2"])
            self.assertEqual(model.artifact_sha256, again.artifact_sha256, kind)
            restored = model_from_dict(json.loads(json.dumps(model.to_dict())))
            for row in self.test[:20]:
                self.assertAlmostEqual(restored.predict_proba(row),
                                       model.predict_proba(row), places=12)
            self.assertEqual(restored.kind, kind)
            self.assertTrue(model.hyperparameters)

    def test_gbm_feature_importances_sum_to_one(self):
        imp = self.models["gradient_boosting"].feature_importances
        self.assertEqual(set(imp), {"x1", "x2"})
        self.assertAlmostEqual(sum(imp.values()), 1.0, places=9)

    def test_bad_kind_and_params_refused(self):
        with self.assertRaises(ValueError):
            train_model("random_forest", self.train, ["x1", "x2"])
        with self.assertRaises(ValueError):
            train_model("mlp", self.train, ["x1", "x2"],
                        params={"hidden_units": 10_000})
        with self.assertRaises(ValueError):
            train_model("gradient_boosting", self.train, ["x1", "x2"],
                        params={"max_depth": 99})
        with self.assertRaises(ValueError):
            train_model("mlp", self.train, ["x1", "x2"],
                        params={"nonsense": 1})
        with self.assertRaises(ValueError):
            model_from_dict({"kind": "svm"})


class CalibrationTests(unittest.TestCase):
    def test_known_answers(self):
        perfect = calibration_report([0.0, 1.0, 0.0, 1.0], [0, 1, 0, 1])
        self.assertEqual((perfect["brier"], perfect["ece"]), (0.0, 0.0))
        coin = calibration_report([0.5, 0.5], [0, 1])
        self.assertAlmostEqual(coin["brier"], 0.25)
        self.assertAlmostEqual(coin["ece"], 0.0)  # 0.5 predicted, 0.5 observed
        over = calibration_report([0.9] * 10, [1] * 5 + [0] * 5)
        self.assertAlmostEqual(over["ece"], 0.4)   # says 90%, happens 50%
        self.assertAlmostEqual(over["mce"], 0.4)
        self.assertAlmostEqual(over["brier"], 0.41)

    def test_empty_bins_reported_not_hidden(self):
        report = calibration_report([0.05] * 4, [0, 0, 0, 1])
        empty = [b for b in report["reliability"] if b["n"] == 0]
        self.assertEqual(len(empty), 9)
        self.assertTrue(all(b["mean_predicted"] is None for b in empty))
        self.assertAlmostEqual(report["ece"], abs(0.05 - 0.25))

    def test_invalid_inputs_refused(self):
        for probs, labels in (([1.5], [1]), ([float("nan")], [0]),
                              ([0.5], [2]), ([], []), ([0.5], [0, 1])):
            with self.assertRaises(ValueError):
                calibration_report(probs, labels)

    def test_evaluate_reports_calibration_with_discrimination(self):
        rng = random.Random(1)
        rows = gen(rng, 300, "e", lambda a, b: 1.5 * a + b)
        metrics = evaluate(train_model("mlp", rows, ["x1", "x2"],
                                       params={"epochs": 100}), rows)
        for key in ("accuracy", "log_loss", "auc", "brier", "ece", "mce"):
            self.assertIn(key, metrics)


class _StubModel:
    """Predicts 0.9 when x1 > 0 else 0.1: disparities known by construction."""
    def predict_proba(self, row):
        return 0.9 if row["x1"] > 0 else 0.1


class FairnessSliceTests(unittest.TestCase):
    def test_known_disparities(self):
        rows = ([{"id": f"a{i}", "x1": -1.0, "x2": 0.0, "label": i % 2}
                 for i in range(40)]
                + [{"id": f"b{i}", "x1": 1.0, "x2": 0.0, "label": i % 2}
                   for i in range(40)])
        result = fairness_slice_eval(_StubModel(), rows, "x1", split_value=0.0)
        self.assertEqual(sum(s["n"] for s in result["slices"].values()), 80)
        d = result["disparities"]
        self.assertAlmostEqual(d["demographic_parity_difference"], 1.0)
        self.assertAlmostEqual(d["equal_opportunity_difference"], 1.0)
        self.assertAlmostEqual(d["equalized_odds_difference"], 1.0)
        self.assertFalse(result["insufficient_data"])

    def test_insufficient_and_undefined_rates_are_flagged_not_invented(self):
        rows = ([{"id": f"a{i}", "x1": -1.0, "x2": 0.0, "label": 0}
                 for i in range(5)]  # no positives: TPR undefined
                + [{"id": f"b{i}", "x1": 1.0, "x2": 0.0, "label": i % 2}
                   for i in range(40)])
        result = fairness_slice_eval(_StubModel(), rows, "x1", split_value=0.0)
        low = result["slices"]["x1<=0.0"]
        self.assertTrue(low["insufficient_data"])
        self.assertIsNone(low["tpr"])
        self.assertTrue(result["insufficient_data"])
        self.assertIsNone(result["disparities"]["equal_opportunity_difference"])

    def test_missing_slice_feature_refused(self):
        with self.assertRaises(ValueError):
            fairness_slice_eval(_StubModel(),
                                [{"id": "1", "x1": 0.0, "label": 0}], "age")


class PipelineKindsAndPredictTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        rng = random.Random(42)
        self.train_path = write_csv(
            os.path.join(self.dir, "train.csv"),
            gen(rng, 700, "v", lambda a, b: 1.9 * a + 1.4 * b - 0.3))
        self.state = empty_state()

    def _register(self, version, kind, params=None):
        return train_and_register(self.state, self.dir, "m", version,
                                  self.train_path, DEMO_SCHEMA,
                                  model_kind=kind, model_params=params)

    def test_all_kinds_register_with_calibration_and_fairness(self):
        for version, kind, params in (
                ("1", "logistic_regression", None),
                ("2", "mlp", {"epochs": 150}),
                ("3", "gradient_boosting", {"n_estimators": 40})):
            result = self._register(version, kind, params)
            self.assertEqual(result["status"], "registered")
            record = self.state["models"][f"m:{version}"]
            self.assertEqual(record["model_kind"], kind)
            self.assertEqual(len(record["calibration"]["reliability"]), 10)
            self.assertIn("demographic_parity_difference",
                          record["fairness"]["disparities"])
            for key in ("brier", "ece", "mce"):
                self.assertIn(key, record["metrics"])

    def test_canary_across_model_kinds(self):
        self._register("1", "logistic_regression")
        approve(self.state, "m", "1", "reviewer")
        promote(self.state, "m", "1")
        self._register("2", "gradient_boosting", {"n_estimators": 40})
        approve(self.state, "m", "2", "reviewer")
        rng = random.Random(9)
        traffic = write_csv(os.path.join(self.dir, "traffic.csv"),
                            gen(rng, 300, "t", lambda a, b: 1.9 * a + 1.4 * b - 0.3))
        result = canary_evaluate(self.state, self.dir, "m", "2", traffic,
                                 DEMO_SCHEMA, promote_on_pass=False)
        self.assertIn(result["decision"], ("pass", "rollback"))
        self.assertIn("ece", result["canary_metrics"])

    def test_predict_quarantines_and_hash_checks(self):
        self._register("1", "mlp", {"epochs": 100})
        approve(self.state, "m", "1", "reviewer")
        promote(self.state, "m", "1")
        rows = [{"id": f"p{i}", "x1": 0.1 * i, "x2": -0.1 * i}
                for i in range(20)]
        path = write_csv(os.path.join(self.dir, "new.csv"), rows,
                         fields=("id", "x1", "x2"))
        with open(path, "a", encoding="utf-8") as fh:
            fh.write("bad,999,0\n")  # out of schema range: quarantined
        result = predict_file(self.state, self.dir, "m", path)
        self.assertEqual(len(result["predictions"]), 20)
        self.assertEqual(result["ingestion"]["rows_quarantined"], 1)
        self.assertTrue(all(0.0 <= p["probability"] <= 1.0
                            for p in result["predictions"]))
        # Tamper with the artifact file: scoring must refuse.
        artifact_path = os.path.join(self.dir, "artifacts", "m-1.json")
        with open(artifact_path, "ab") as fh:
            fh.write(b" ")
        with self.assertRaises(GateError):
            predict_file(self.state, self.dir, "m", path)

    def test_predict_refuses_swapped_model_inside_artifact(self):
        self._register("1", "logistic_regression")
        record = self.state["models"]["m:1"]
        artifact_path = os.path.join(self.dir, "artifacts", "m-1.json")
        with open(artifact_path, encoding="utf-8") as fh:
            artifact = json.load(fh)
        artifact["model"]["weights"] = [0.0, 0.0]  # swap the weights...
        raw = json.dumps(artifact, sort_keys=True, indent=2).encode()
        with open(artifact_path, "wb") as fh:
            fh.write(raw)
        # ...and fix the file hash so only the model hash can catch it.
        record["artifact_file_sha256"] = hashlib.sha256(raw).hexdigest()
        path = write_csv(os.path.join(self.dir, "new.csv"),
                         [{"id": "p0", "x1": 0.0, "x2": 0.0}],
                         fields=("id", "x1", "x2"))
        with self.assertRaises(GateError):
            predict_file(self.state, self.dir, "m", path, version="1")

    def test_predict_unknown_or_unpromoted_refused(self):
        self._register("1", "logistic_regression")  # staging, not production
        path = write_csv(os.path.join(self.dir, "new.csv"),
                         [{"id": "p0", "x1": 0.0, "x2": 0.0}],
                         fields=("id", "x1", "x2"))
        with self.assertRaises(GateError):
            predict_file(self.state, self.dir, "m", path)  # no production
        with self.assertRaises(GateError):
            predict_file(self.state, self.dir, "m", path, version="9")


class ModelCardAndCliTests(unittest.TestCase):
    def test_card_sections_and_not_evaluated_honesty(self):
        record = {"name": "m", "version": "1", "state": "staging",
                  "run_id": "run-x", "model_kind": "mlp",
                  "metrics": {"n": 10, "accuracy": 0.9, "ece": 0.05},
                  "schema": DEMO_SCHEMA.to_dict(),
                  "schema_fingerprint": DEMO_SCHEMA.fingerprint,
                  "dataset_sha256": "a" * 64, "artifact_sha256": "b" * 64,
                  "artifact_file_sha256": "c" * 64, "approvals": [],
                  "thresholds": {"accuracy": 0.8}, "ingestion": {}}
        card = generate_model_card(record)
        for section in ("## Intended use and scope", "## Holdout metrics",
                        "## Calibration", "## Fairness slices",
                        "## Limitations", "serves no model over a network",
                        "Not evaluated for this record"):
            self.assertIn(section, card)

    def test_cli_train_predict_model_card(self):
        workdir = tempfile.mkdtemp()
        rng = random.Random(42)
        train_path = write_csv(
            os.path.join(workdir, "train.csv"),
            gen(rng, 700, "v", lambda a, b: 1.9 * a + 1.4 * b - 0.3))
        schema_path = os.path.join(workdir, "schema.json")
        with open(schema_path, "w", encoding="utf-8") as fh:
            json.dump(DEMO_SCHEMA.to_dict(), fh)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = cli_main(["train", "--workdir", workdir, "--name", "m",
                           "--version", "1", "--file", train_path,
                           "--schema", schema_path, "--model-kind", "mlp",
                           "--model-params", '{"epochs": 120}',
                           "--approve-by", "reviewer", "--promote"])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out.getvalue())["model_kind"], "mlp")

        new_path = write_csv(os.path.join(workdir, "new.csv"),
                             [{"id": f"p{i}", "x1": 0.2 * i, "x2": 0.0}
                              for i in range(10)], fields=("id", "x1", "x2"))
        pred_path = os.path.join(workdir, "preds.jsonl")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = cli_main(["predict", "--workdir", workdir, "--model", "m",
                           "--file", new_path, "--out", pred_path])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out.getvalue())["predictions_written"], 10)
        with open(pred_path, encoding="utf-8") as fh:
            preds = [json.loads(line) for line in fh]
        self.assertEqual(len(preds), 10)
        self.assertTrue(all(set(p) == {"id", "probability", "prediction"}
                            for p in preds))

        card_path = os.path.join(workdir, "card.md")
        with contextlib.redirect_stdout(io.StringIO()):
            rc = cli_main(["model-card", "--workdir", workdir, "--model", "m",
                           "--out", card_path])
        self.assertEqual(rc, 0)
        with open(card_path, encoding="utf-8") as fh:
            card = fh.read()
        self.assertIn("# Model card: m 1", card)
        self.assertIn("demographic_parity_difference", card)
        # Predict audit event persisted to the store.
        state = FileStore(os.path.join(workdir, "registry.json")).load()
        self.assertIn("model.predict",
                      [e["action"] for e in state["audit"]])


    def test_cli_promote_gate_refusal_keeps_registration(self):
        # A model below the accuracy threshold: --promote must be refused
        # cleanly (rc 1, JSON), and the registration must still persist.
        workdir = tempfile.mkdtemp()
        rng = random.Random(3)
        rows = gen(rng, 300, "n", lambda a, b: 0.0)  # pure noise labels
        train_path = write_csv(os.path.join(workdir, "train.csv"), rows)
        schema_path = os.path.join(workdir, "schema.json")
        with open(schema_path, "w", encoding="utf-8") as fh:
            json.dump(DEMO_SCHEMA.to_dict(), fh)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = cli_main(["train", "--workdir", workdir, "--name", "m",
                           "--version", "1", "--file", train_path,
                           "--schema", schema_path,
                           "--approve-by", "reviewer", "--promote"])
        self.assertEqual(rc, 1)
        result = json.loads(out.getvalue())
        self.assertEqual(result["status"], "registered")
        self.assertFalse(result["promoted"])
        self.assertIn("below threshold", result["promote_error"])
        state = FileStore(os.path.join(workdir, "registry.json")).load()
        self.assertEqual(state["models"]["m:1"]["state"], "staging")


if __name__ == "__main__":
    unittest.main()
