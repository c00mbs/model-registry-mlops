"""Human-readable promotion and drift reports built from registry/tracker state."""


def gate_report(registry, name, version):
    """Explain, gate by gate, whether a version may move to staging/production."""
    mv = registry.get(name, version)
    checks = []
    for metric, threshold in sorted(registry.thresholds.items()):
        value = mv.metrics.get(metric)
        checks.append({
            "gate": f"eval:{metric}",
            "passed": value is not None and value >= threshold,
            "detail": f"{metric}={value} threshold={threshold}",
        })
    checks.append({
        "gate": "approval",
        "passed": bool(mv.approvals),
        "detail": f"approvals={mv.approvals}",
    })
    checks.append({
        "gate": "state",
        "passed": mv.state in ("registered", "staging"),
        "detail": f"state={mv.state}",
    })
    return {
        "model": f"{name}:{version}",
        "state": mv.state,
        "checks": checks,
        "ready_for_staging": all(c["passed"] for c in checks if c["gate"].startswith("eval:")),
        "ready_for_production": all(c["passed"] for c in checks) and mv.state == "staging",
    }


def promotion_report(registry, tracker, name, version):
    """Markdown summary tying a model version back to its run, metrics, and gates."""
    mv = registry.get(name, version)
    gates = gate_report(registry, name, version)
    lines = [
        f"# Promotion report: {name}:{version}",
        "",
        f"- State: {mv.state}",
        f"- Source run: {mv.run_id}",
        f"- Approvals: {', '.join(mv.approvals) or 'none'}",
        f"- Ready for staging: {gates['ready_for_staging']}",
        f"- Ready for production: {gates['ready_for_production']}",
        "",
        "## Metrics",
    ]
    for metric in sorted(mv.metrics):
        lines.append(f"- {metric}: {mv.metrics[metric]}")
    lines += ["", "## Gates"]
    for check in gates["checks"]:
        mark = "PASS" if check["passed"] else "FAIL"
        lines.append(f"- [{mark}] {check['gate']}: {check['detail']}")
    try:
        run = tracker.get(mv.run_id)
    except KeyError:
        run = None
    if run is not None:
        lines += ["", "## Lineage", f"- Experiment: {run.experiment}",
                  f"- Ancestry: {' -> '.join(tracker.ancestry(run.run_id))}"]
        for artifact in sorted(run.artifacts):
            lines.append(f"- Artifact {artifact}: sha256={run.artifacts[artifact]['sha256']}")
    lines += ["", "## History"]
    for state, actor in mv.history:
        lines.append(f"- {state} (by {actor})")
    return "\n".join(lines) + "\n"


def drift_report(detector, reference, current, feature="feature"):
    """Markdown drift summary for one feature; numbers come from the detector."""
    result = detector.check(reference, current)
    verdict = "DRIFT" if result["drifted"] else "stable"
    return (
        f"# Drift report: {feature}\n\n"
        f"- Verdict: {verdict} ({result['severity']})\n"
        f"- PSI: {result['psi']:.4f} (threshold {result['psi_threshold']})\n"
        f"- KS D: {result['ks']:.4f} (threshold {result['ks_threshold']})\n"
        f"- Reference n={len(list(reference))}, current n={len(list(current))}\n"
    )


def compare_runs(tracker, run_a, run_b):
    """Metric-by-metric delta between two runs (final logged value per metric)."""
    a, b = tracker.get(run_a), tracker.get(run_b)
    metrics = sorted(set(a.metrics) | set(b.metrics))
    comparison = {}
    for metric in metrics:
        va = a.metrics[metric][-1]["value"] if metric in a.metrics else None
        vb = b.metrics[metric][-1]["value"] if metric in b.metrics else None
        comparison[metric] = {
            "a": va, "b": vb,
            "delta": (vb - va) if va is not None and vb is not None else None,
        }
    return {"run_a": run_a, "run_b": run_b, "metrics": comparison,
            "param_differences": {
                k: (a.params.get(k), b.params.get(k))
                for k in sorted(set(a.params) | set(b.params))
                if a.params.get(k) != b.params.get(k)}}
