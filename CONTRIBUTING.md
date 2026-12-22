# Contributing

1. Keep the core Python standard-library only unless a change is explicitly justified.
2. Add or update tests for behavior changes; tests must import the real package modules.
3. Keep eval data fictional/synthetic and labeled as such. Never add real customer, personal, or credential data.
4. Run `python -m unittest discover -s tests -v` and `python eval/run_eval.py` before proposing a change.
5. Document honest limits: do not claim live external services, live LLMs, or production deployment where none exists.
