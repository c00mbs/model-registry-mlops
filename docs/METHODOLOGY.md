# Methodology

All evaluation data is fictional/synthetic and labeled as such. No real model, customer, or production traffic is used.

- Drift: 20 stable pairs and 20 shifted pairs (mean shifts 0.8/1.0/1.2, unit variance), 400 samples each, seed 42. A pair is flagged when PSI >= 0.20 or two-sample KS D >= 0.20. Precision/recall are computed against the known stable/shifted label.
- Gates: 8 hand-labeled lifecycle cases covering threshold pass/fail, missing metric, missing approval, illegal direct-to-production, and archive.
- Rollback: 5 canary scenarios with known production/canary metrics and a 0.02 maximum regression; rollback is expected only when regression exceeds the limit.
- Determinism: fixed seed and stdlib-only code; repeated runs must produce identical output.
