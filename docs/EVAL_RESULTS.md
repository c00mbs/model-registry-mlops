# Evaluation results

Measured by running `PYTHONPATH=src python eval/run_eval.py` and `PYTHONPATH=src python -m unittest discover -s tests` on 2026-12-22 (Python 3.12). Method: `docs/METHODOLOGY.md`. All data fictional/synthetic.

Recorded run (2026-12-22, Python 3.12, seed 42, fictional/synthetic data only):

| Check | Result |
|---|---|
| Drift detection (20 stable + 20 shifted, n=400 each) | precision 1.0, recall 1.0 (TP 20, TN 20, FP 0, FN 0) |
| Lifecycle gate correctness (8 labeled cases) | 8/8 = 1.0 |
| Canary rollback scenarios (5) | 5/5 = 1.0 |
| Unit tests | 12 passed |

Raw eval output:

```json
{
  "drift": {"fn": 0, "fp": 0, "precision": 1.0, "recall": 1.0, "tn": 20, "tp": 20},
  "gates": {"accuracy": 1.0, "correct": 8, "total": 8},
  "rollback": {"accuracy": 1.0, "correct": 5, "total": 5}
}
```

Note: perfect drift scores reflect large synthetic mean shifts (0.8-1.2 sigma); they do not claim performance on subtle or real-world drift.
