# Changelog

## 0.3.0 - 2026-12-22
- Core-AI depth: two new from-scratch model kinds behind the same
  train/register/canary/predict contract as logistic regression — `mlp`
  (one tanh hidden layer, full-batch backpropagation, seeded Xavier init
  recorded in the artifact) and `gradient_boosting` (log-loss Newton
  leaves, exact greedy split search over deterministic quantile
  thresholds, split-gain feature importances). `train_model` /
  `model_from_dict` dispatch by kind; unknown kinds and out-of-bounds
  hyperparameters refuse. All kinds are byte-deterministic.
- Calibration + fairness on every registration (`analysis.py`): Brier,
  ECE, MCE and the full reliability table (empty bins shown), and
  fairness-slice evaluation (selection/TPR/FPR per slice,
  demographic-parity / equal-opportunity / equalized-odds differences,
  undefined rates as null, small slices flagged). `evaluate` now always
  reports calibration alongside accuracy/log-loss/AUC.
- Inference: `predict` CLI + `pipeline.predict_file` — offline batch
  scoring of a file against the model's own schema, artifact file hash,
  model hash, and schema fingerprint all checked before scoring; bad
  rows quarantined, predict events audit-logged. Not a serving endpoint.
- `train` CLI (any kind, `--model-params`, `--slice-feature`,
  `--approve-by`/`--promote` through the same gates) and `model-card`
  CLI rendering a card from the persisted record (`model_card.py`);
  unevaluated sections state so explicitly.
- Demo extended: MLP v3.0.0 + GBM v3.1.0 registration, offline predict
  of production, model cards written to `cards/`. Eval extended with
  interaction-rule model-kind comparison, calibration/fairness known
  answers, and predict + artifact-tamper checks. 19 new tests (41
  total). Demo/eval verified byte-identical across 3 runs.

## 0.2.0 - 2026-12-22
- Operational, file-backed pipeline on top of the in-memory core:
  versioned feature schema with fingerprint + breaking-change detection
  (`schema.py`); CSV/JSONL ingestion with per-row quarantine and dataset
  gates for leakage/class-collapse/duplicates/constant features
  (`ingestion.py`); deterministic logistic regression with id-hash holdout
  (`model.py`); atomic checksum-enveloped JSON store with lock file and
  hash-chained audit (`store.py`); train/register/promote/canary/rollback
  with persisted lineage (`pipeline.py`).
- CLI: `python -m model_registry demo|ingest|status|verify`. The demo runs
  the full loop on synthetic files (adversarial ingestion, leakage block,
  poisoned-model canary rollback, clean canary promotion, drift alert,
  gated rollback), reloading state from disk between stages. Note:
  `python -m model_registry` with no subcommand now prints usage instead
  of the old drift printout.
- Eval extended with adversarial quarantine, dataset-gate, schema
  compatibility, demo-decision, and store-tamper checks; 10 new tests
  (22 total). Demo/eval verified byte-identical across 3 runs.

## 0.1.0 - 2026-12-22
- Initial public-ready release: deterministic core, tests, labeled fictional/synthetic evaluation, methodology and measured results.
