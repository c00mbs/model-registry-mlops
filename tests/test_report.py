import sys, unittest
sys.path.insert(0, "src")
from model_registry import ExperimentTracker, ModelRegistry, DriftDetector
from model_registry.report import gate_report, promotion_report, drift_report, compare_runs


class T(unittest.TestCase):
    def setUp(self):
        self.tracker = ExperimentTracker()
        self.tracker.create_run("exp", run_id="r1")
        self.tracker.log_param("r1", "lr", 0.01)
        self.tracker.log_metric("r1", "accuracy", 0.91)
        self.tracker.log_artifact("r1", "model.bin", b"weights")
        self.tracker.finish("r1")
        self.tracker.create_run("exp", run_id="r2")
        self.tracker.log_param("r2", "lr", 0.02)
        self.tracker.log_metric("r2", "accuracy", 0.93)
        self.tracker.finish("r2")
        self.registry = ModelRegistry({"accuracy": 0.80})
        self.registry.register("m", "1", "r1", {"accuracy": 0.91})

    def test_gate_report_explains_missing_approval(self):
        report = gate_report(self.registry, "m", "1")
        self.assertTrue(report["ready_for_staging"])
        self.assertFalse(report["ready_for_production"])
        approval = [c for c in report["checks"] if c["gate"] == "approval"][0]
        self.assertFalse(approval["passed"])

    def test_promotion_report_ties_run_and_gates(self):
        self.registry.transition("m", "1", "staging")
        self.registry.approve("m", "1", "reviewer")
        text = promotion_report(self.registry, self.tracker, "m", "1")
        self.assertIn("Source run: r1", text)
        self.assertIn("Ready for production: True", text)
        self.assertIn("sha256=", text)

    def test_drift_and_compare(self):
        text = drift_report(DriftDetector(), [0.1] * 50 + [0.2] * 50,
                            [0.9] * 50 + [1.0] * 50, feature="score")
        self.assertIn("DRIFT", text)
        cmp = compare_runs(self.tracker, "r1", "r2")
        self.assertAlmostEqual(cmp["metrics"]["accuracy"]["delta"], 0.02)
        self.assertIn("lr", cmp["param_differences"])


if __name__ == "__main__":
    unittest.main()
