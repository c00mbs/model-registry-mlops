# model-registry-mlops

Deterministic, standard-library-only MLOps core: experiment tracking, a gated model registry lifecycle, drift detection (PSI + two-sample KS implemented from scratch), and a shadow/canary deployment simulator with automatic rollback. Built by Stephanie Coombs (c00mbs).

**Honest scope:** this is an in-memory, single-process reference implementation. It serves no model, routes no real traffic, calls no external service, and stores nothing persistently. The deployment component is a simulator. All examples and evaluation data are fictional/synthetic and labeled as such.

## Problem
Model promotion decisions are often scattered across notebooks, dashboards, and chat approvals, which makes it hard to answer: which run produced this version, did it pass its eval thresholds, who approved it, has its input distribution drifted, and what happens if a canary regresses? This project puts those decisions in one auditable, testable core.

## Architecture
- `tracking.py` — runs with params, metric histories, SHA-256 content-hashed artifacts, parent-run lineage, best-run selection.
- `registry.py` — lifecycle state machine `registered -> staging -> production -> archived` with policy gates: eval thresholds for staging/production, at least one approval for production, superseding the prior production version, and gated rollback to a prior version.
- `drift.py` — Population Stability Index (quantile bins, smoothed) and two-sample Kolmogorov-Smirnov D, both from scratch; `DriftDetector` combines them with configurable thresholds.
- `deployment.py` — shadow mode (scores silently, never serves), canary mode with stable hash-bucket traffic splits, automatic rollback when metric regression exceeds a limit, and promotion through the registry gates.
- `audit.py` — append-only audit log with a SHA-256 hash chain and verification.
- `report.py` — gate-by-gate explanations, promotion reports tying version to run/artifacts/history, drift reports, run comparison.
- `config.py` — validated JSON config (`config.example.json`).

## Quickstart
```bash
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python eval/run_eval.py
PYTHONPATH=src python -m model_registry
```
No dependencies to install: Python >= 3.10 standard library only (`requirements.txt` / `requirements.lock` record that explicitly).

## Measured evaluation
See `docs/METHODOLOGY.md` for method and `docs/EVAL_RESULTS.md` for the recorded measured run. Summary of the recorded run is inserted below after measurement.

Recorded run (2026-12-22, Python 3.12, seed 42, fictional/synthetic data only):

| Check | Result |
|---|---|
| Drift detection (20 stable + 20 shifted, n=400 each) | precision 1.0, recall 1.0 (TP 20, TN 20, FP 0, FN 0) |
| Lifecycle gate correctness (8 labeled cases) | 8/8 = 1.0 |
| Canary rollback scenarios (5) | 5/5 = 1.0 |
| Unit tests | 12 passed |

## Decisions
- **Deterministic core, no hidden services.** Every gate, hash, and routing decision is reproducible from inputs; canary bucketing is a stable hash of the request id.
- **Gates cannot be bypassed by rollback.** Rollback restores a prior version only if it still passes eval thresholds and has an approval; the bypass is only of staging order, and it is recorded in history and audit.
- **PSI + KS together.** PSI is sensitive to shape/bin shifts; KS is a distribution-free CDF distance. Either exceeding its threshold flags drift, trading some false positives for sensitivity — measured in the eval.
- **In-memory by design.** Persistence, auth, and serving are out of scope and listed as limits rather than simulated as if real.

## Limits
- In-memory only: state is lost on process exit; no database, API server, authentication, or multi-user concurrency control.
- No real model serving, traffic routing, or metric collection; canary/shadow behavior is simulated with caller-supplied metrics.
- Drift thresholds (PSI/KS 0.20) are conventional defaults, not calibrated on any real workload; the eval uses synthetic Gaussians only.
- Approval is a recorded name string, not identity verification.
- Artifact content is hashed, not stored.
