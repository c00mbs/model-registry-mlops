# model-registry-mlops

Deterministic, standard-library-only, **file-backed** MLOps pipeline with
three from-scratch model kinds — logistic regression, a one-hidden-layer MLP
neural network (backpropagation), and gradient-boosted trees — all trainable,
registerable, canary-evaluated, and batch-scored through the same gated
pipeline: schema-gated ingestion with quarantine, calibration (Brier/ECE/MCE
+ reliability table) and fairness-slice evaluation on every holdout, model
cards rendered from the persisted record, a registry with lineage and a
hash-chained audit log, drift detection (PSI + two-sample KS from scratch),
and canary evaluation on scored files with automatic rollback. Built by
Stephanie Coombs (c00mbs).

**Honest scope:** single-host, single-writer (lock file), JSON store on disk. It
serves no model over a network, routes no live traffic, and has no auth — canary
"traffic" is a labeled file scored offline, and approvals are recorded names, not
identity verification. All demo/eval data is synthetic and labeled as such.

## The loop it actually runs

```bash
PYTHONPATH=src python -m model_registry demo --workdir demo-out
PYTHONPATH=src python -m model_registry train --workdir demo-out --name m --version 1 \
    --file data.csv --schema schema.example.json --model-kind mlp
PYTHONPATH=src python -m model_registry predict --workdir demo-out --model m \
    --file new.csv --out predictions.jsonl
PYTHONPATH=src python -m model_registry model-card --workdir demo-out --model m --version 1
PYTHONPATH=src python -m model_registry status --workdir demo-out
PYTHONPATH=src python -m model_registry verify --workdir demo-out
PYTHONPATH=src python -m model_registry ingest --file data.csv --schema schema.example.json
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python eval/run_eval.py
```

The demo writes synthetic data files, then runs — reloading the store from disk
between every stage, so nothing lives only in memory:

1. **Adversarial ingestion** — 70-row JSONL with 10 planted defects (NaN, inf,
   boolean-as-number, duplicate id, missing/extra fields, non-binary label,
   out-of-range, text, broken JSON): 60 accepted, 10 quarantined with reasons.
2. **Leakage gate** — a training set where `x1` *is* the label is blocked before
   training (`label_leakage:x1`).
3. **Train v1** — deterministic logistic regression, id-hash holdout, artifact
   file + dataset/schema/run lineage persisted; approved and promoted.
4. **Poisoned v2 canary** — trained on flipped labels. Its own holdout accuracy
   is 0.873 (it learned the poison perfectly — holdout cannot catch this), but
   on clean canary traffic it scores 0.168 vs production 0.840, so the canary
   rolls it back automatically. Production never moves.
5. **Clean v2 canary** — 0.840 vs 0.840, no major drift: promoted.
6. **Drift + rollback** — shifted traffic trips major PSI/KS drift on `x1`;
   operator rolls production back to v1 through the same eval/approval/schema
   gates (rollback bypasses staging order only). Rollback does not fix drift;
   it restores the last known-good while the drift is investigated, and the
   report says so.
7. **MLP + gradient boosting** — v3.0.0 (MLP) and v3.1.0 (gradient boosting)
   train and register through the identical pipeline on the same data, each
   with holdout calibration and fairness slices persisted. On this linear
   synthetic rule they do *not* beat logistic regression (holdout accuracy
   0.811 / 0.791 vs 0.811) — the eval's interaction-rule data, which a linear
   model cannot represent, is where they earn their keep (0.808 / 0.802 vs
   0.468). Both numbers are reported; neither is cherry-picked.
8. **Offline predict + model cards** — production v1 batch-scores an
   unlabeled file (500 rows, artifact hash checked first; tampering refuses
   scoring), and model cards for v1/v3.0.0/v3.1.0 are rendered from the
   persisted records into `cards/`.

Outputs: `demo-out/report.json` + `report.md`, `registry.json` (checksum-enveloped
store), `artifacts/<model>-<version>.json` (weights + schema + reference sample,
hash-checked before any scoring), `data/*.csv|jsonl`.

## Architecture
- `schema.py` — versioned feature schema, SHA-256 fingerprint, breaking-change
  classification (removed/retyped/narrowed = breaking; additive = compatible),
  strict cell coercion (rejects bool-as-number, NaN/inf in any spelling).
- `ingestion.py` — CSV/JSONL from disk, byte-hash of the exact file, per-row
  quarantine with reason histogram (bad rows counted, never silently dropped),
  dataset gates: min rows, exact-duplicate ratio, constant feature, class
  collapse, label leakage (|corr| ≥ 0.99). Size/row/field caps.
- `model.py` — three from-scratch model kinds behind one contract
  (`train`/`predict_proba`/`to_dict`/`from_dict`/`artifact_sha256`):
  logistic regression (full-batch GD), MLP (tanh hidden layer, backprop,
  seeded Xavier init — the seed is recorded in the artifact), and gradient
  boosting (log-loss Newton leaves, exact greedy split search over
  deterministic quantile thresholds, split-gain feature importances).
  Same rows → byte-identical artifact for every kind; id-hash holdout split;
  `evaluate` always reports accuracy/log-loss/AUC **with** Brier/ECE/MCE.
- `analysis.py` — calibration (ECE/MCE/Brier + reliability table; empty bins
  shown, never treated as calibrated) and fairness-slice evaluation
  (selection/TPR/FPR per slice; demographic-parity, equal-opportunity, and
  equalized-odds differences; undefined rates are `None`, small slices are
  flagged `insufficient_data`). Slices split a named feature at its median —
  a diagnostic grouping, not a protected attribute.
- `model_card.py` — Markdown model card rendered from the persisted record:
  intended use/scope, lineage hashes, hyperparameters, holdout metrics,
  reliability table, fairness slices, limitations. Unevaluated sections say
  so explicitly instead of disappearing.
- `store.py` — atomic JSON store (tmp + fsync + rename, `.bak` kept), SHA-256
  checksum envelope (tampering fails load), lock file, hash-chained audit with
  logical sequence numbers (keeps demo output byte-identical across runs).
- `pipeline.py` — train/register any model kind with lineage (dataset → run
  → model → artifact, parent version) plus persisted calibration/fairness,
  gated promote/rollback (thresholds + approval + schema compatibility vs
  incumbent), canary scoring of prod vs candidate (any kind vs any kind) on
  one labeled file with drift vs the production reference sample, and
  `predict_file`: offline batch inference that hash-checks the artifact
  file, the model inside it, and the schema fingerprint before scoring,
  quarantining bad input rows instead of scoring them.
- `tracking.py`, `registry.py`, `drift.py`, `deployment.py`, `audit.py`,
  `report.py`, `config.py` — the original in-memory core (experiment tracking,
  lifecycle state machine, PSI/KS, shadow/canary simulator, reports), still
  tested; the pipeline is the operational path on top of the same gates.

## Measured evaluation
Recorded 2026-12-22, Python 3.12, fixed seeds, synthetic data only; demo and
eval each run 3× with byte-identical output (`report.json` sha256
`50543473…`, eval stdout sha256 `470ea9a2…`). Method:
`docs/METHODOLOGY.md`, full numbers: `docs/EVAL_RESULTS.md`.

| Check | Result |
|---|---|
| Interaction-rule accuracy (linear model cannot represent it) | logistic 0.468, MLP 0.808, gradient boosting 0.802 |
| Interaction-rule ECE | logistic 0.058, MLP 0.030, GBM 0.055 |
| Calibration known answers (perfect/coin/overconfident) | 3/3 exact |
| Fairness known answers (constructed disparity + tiny-slice flag) | 2/2 |
| Predict: rows scored / artifact tamper refused | 20/20, refused |
| Adversarial quarantine (11 planted defects) | 11/11 quarantined, 80/80 good rows accepted |
| Dataset gates (leakage/collapse/duplicates/constant) | 4/4 caught |
| Schema compatibility cases | 5/5 |
| Demo canary decisions | poisoned → rollback, clean → promote |
| Store tamper detection | detected (checksum mismatch) |
| Drift detection (20 stable + 20 shifted) | precision 1.0, recall 1.0 |
| Lifecycle gates / rollback scenarios | 8/8, 5/5 |
| Unit tests | 41 passed |

## Decisions
- **Holdout is not a safety gate.** The poisoned model had the *best* holdout
  in the demo. Promotion requires canary scoring against production on
  independently labeled traffic; that is the gate that caught it.
- **Quarantine, don't coerce.** Bad rows are counted with reasons; a file that
  is 90% garbage produces a loud report, not a quietly smaller dataset.
- **Gates cannot be bypassed by rollback**, and schema-breaking candidates
  cannot promote over an incumbent trained on the old contract.
- **Determinism as an audit feature.** No unseeded RNG anywhere (the MLP's
  init seed is a recorded hyperparameter), logical audit sequence, id-hash
  splits/bucketing: identical inputs give byte-identical store and report,
  verified 3×.
- **Calibration is not discrimination.** On interaction data the logistic
  model is nearly useless (accuracy 0.468, AUC 0.483) yet reasonably
  calibrated (ECE 0.058) because it predicts near the base rate. That is
  why `evaluate` never reports one without the other.
- **Fairness slices are diagnostics, not verdicts.** The demo slices on
  `x1`, the strongest predictive feature, so selection-rate disparity is
  large by construction (~0.62-0.71). The slice machinery proves the
  arithmetic and flags insufficient data; it does not certify fairness
  for any real population, and the model card says so.

## Limits
- Single host, single writer; the lock file is not distributed coordination.
- No serving, network API, auth, or live traffic; canary traffic is an offline
  labeled file, so label delay/quality in real traffic is out of scope.
- Three small from-scratch model kinds (logistic / one-hidden-layer MLP /
  depth-bounded GBM) sized for tabular files, not a deep-learning framework;
  drift thresholds (PSI/KS 0.20) are conventional defaults, not calibrated
  on a real workload. Training is pure-Python loops — fine at demo scale
  (hundreds-thousands of rows), not a big-data trainer.
- `predict` is offline batch inference over a file. There is no serving
  endpoint, and calling it one would be a lie.
- Reference sample for drift is capped at 1000 training rows per feature.
- Approval is a recorded name string, not identity verification.
