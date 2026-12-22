# Evaluation results

Measured 2026-12-22 (Python 3.12, fixed seeds, synthetic data only) by running
`PYTHONPATH=src python eval/run_eval.py`, `PYTHONPATH=src python -m unittest
discover -s tests`, and `PYTHONPATH=src python -m model_registry demo
--workdir <dir>`, each 3 times. All three demo runs produced byte-identical
`report.json` (sha256 50543473d0f0c7ffd8c815ea39b6b82746f090b732eb0b7ced6635a1af076289),
`registry.json` (479d790d…), and model cards; all three eval runs produced
identical stdout (sha256 470ea9a253efd2e6c2cb131a40630b1043d37f88a2ce3c3910899bc36b7e8078).
Method: `docs/METHODOLOGY.md`.

| Check | Result |
|---|---|
| Interaction-rule accuracy (900 train / 500 test, seed 123) | logistic 0.468, MLP 0.808, gradient boosting 0.802 |
| Interaction-rule AUC / log-loss / Brier / ECE | logistic 0.483 / 0.697 / 0.252 / 0.058; MLP 0.903 / 0.387 / 0.127 / 0.030; GBM 0.888 / 0.422 / 0.135 / 0.055 |
| Nonlinear advantage > linear + 0.15 accuracy (labeled expectation) | true for both kinds |
| Calibration known answers (perfect / coin / overconfident) | 3/3 exact |
| Fairness known answers (constructed disparity 1.0; tiny-slice flag + undefined TPR) | 2/2 |
| Predict offline (MLP via pipeline) | 20/20 rows scored; artifact tamper refused |
| Adversarial quarantine | 11/11 planted defects quarantined, 80/80 good rows accepted (exact) |
| Dataset gates (leakage, class collapse, duplicates, constant) | 4/4 |
| Schema compatibility | 5/5 |
| Demo canary decisions | ["rollback", "promote"] as labeled |
| Demo store verify (checksum + audit chain) | ok, 25 audit events, 21 lineage edges, 5 models |
| Store tamper detection | detected |
| Drift detection (20 stable + 20 shifted, n=400) | precision 1.0, recall 1.0 (TP 20, TN 20, FP 0, FN 0) |
| Lifecycle gate correctness | 8/8 |
| Canary rollback scenarios (simulator) | 5/5 |
| Unit tests | 41 passed |

Demo stage measurements: v1 holdout 0.834; poisoned v2 holdout 0.873 but
canary 0.168 vs production 0.840 (regression 0.672 > 0.02, rolled back);
clean v2 holdout 0.811, canary 0.840 vs 0.840 (promoted); drifted traffic
then tripped major drift on x1 and production was rolled back to v1.
MLP v3.0.0 holdout (n=196): accuracy 0.811, AUC 0.885, Brier 0.138,
ECE 0.074, MCE 0.548. Gradient boosting v3.1.0 holdout: accuracy 0.791,
AUC 0.874, Brier 0.148, ECE 0.095, MCE 0.280. On the demo's linear rule
neither nonlinear kind beats logistic regression — reported as measured.
Offline predict of production v1 on 500 unlabeled rows: 500 scored,
0 quarantined, 225 predicted positive, mean probability 0.460.
Fairness slices in the demo split on x1 (the strongest predictive feature),
so demographic-parity differences are large by construction (0.62-0.71);
that is the diagnostic arithmetic working, not a fairness verdict.
Adversarial demo file: 60 accepted / 10 quarantined. Leakage training set
blocked pre-training.

Notes: perfect drift scores reflect large synthetic shifts (0.8-1.2 sigma);
the poisoned model's high holdout is the point of the exercise — holdout
accuracy cannot detect label poisoning, canary comparison can. The logistic
model's ECE on interaction data (0.058) despite chance-level accuracy shows
calibration and discrimination measure different things; both are always
reported. None of this claims performance on real workloads.
