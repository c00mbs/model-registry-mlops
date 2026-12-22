# Methodology

All evaluation data is fictional/synthetic and labeled as such. No real model, customer, or production traffic is used.

- Drift: 20 stable pairs and 20 shifted pairs (mean shifts 0.8/1.0/1.2, unit variance), 400 samples each, seed 42. A pair is flagged when PSI >= 0.20 or two-sample KS D >= 0.20. Precision/recall are computed against the known stable/shifted label.
- Gates: 8 hand-labeled lifecycle cases covering threshold pass/fail, missing metric, missing approval, illegal direct-to-production, and archive.
- Rollback: 5 canary scenarios with known production/canary metrics and a 0.02 maximum regression; rollback is expected only when regression exceeds the limit.
- Determinism: fixed seed and stdlib-only code; repeated runs must produce identical output.

## Operational pipeline (0.2.0)
- Adversarial ingestion: 80 known-good JSONL rows + 11 planted defects (NaN,
  -inf, boolean-as-number, duplicate id, missing field, extra field, label=7,
  below-min, non-numeric text, null id, broken JSON line). Exactness requires
  all 80 good rows accepted and all 11 defects quarantined — no false rejects.
- Dataset gates: four constructed datasets, one per gate (label leakage via
  feature==label, class collapse, exact-duplicate flooding, constant feature);
  each must trip its named gate.
- Schema compatibility: five hand-labeled cases (additive feature, removed
  feature, retyped feature, narrowed range, widened range).
- Demo loop: synthetic Gaussian features, labels from a known logistic rule
  with label noise; poisoned variant flips every training label. Decisions are
  checked against the known ground truth (poisoned must roll back, clean must
  promote). Demo and eval are run 3x and output hashes compared for
  byte-identical determinism.
- Store integrity: a saved store is edited outside the registry (models wiped)
  and load must fail on checksum mismatch.

## Model kinds, calibration, fairness, predict (0.3.0)
- Interaction rule: labels from p = sigmoid(2.2*x1*x2) on Gaussian features
  (900 train / 500 test, seed 123). The rule is pure interaction with no
  linear component, so logistic regression is expected near chance and the
  nonlinear kinds are expected to beat it by >0.15 accuracy — a labeled
  expectation checked, not a benchmark claim. The demo's linear rule is the
  control in the other direction: there the nonlinear kinds must merely be
  competitive, and their (slightly worse) holdout numbers are reported too.
- Calibration known answers are exact arithmetic: perfect predictions
  (Brier 0, ECE 0), constant 0.5 on balanced labels (Brier 0.25, ECE 0),
  constant 0.9 with 50% observed (Brier 0.41, ECE 0.4). ECE uses 10
  equal-width bins, bin-size weighted, empty bins excluded and reported.
- Fairness known answers use a stub model predicting by slice sign, so the
  true disparities are 1.0 by construction; a 5-row slice with no positives
  must be flagged insufficient with TPR undefined (null), not 0.
- Predict check registers an MLP through the real pipeline, promotes it,
  scores a 20-row unlabeled file, then appends a byte to the artifact file
  and requires scoring to refuse on hash mismatch.
- Determinism: demo and eval each run 3x; report.json, registry.json, model
  cards, and eval stdout hashes compared byte-for-byte.
