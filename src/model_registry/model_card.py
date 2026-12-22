"""Model card generation from registry state — no hand-written numbers.

A card is rendered from the persisted model record (and, when available,
its hash-checked artifact), so every metric, hash, and hyperparameter on
the card is the one the registry actually recorded. Sections that were
not evaluated say so explicitly instead of being omitted, because a
missing fairness section and a passed fairness section must not look the
same. The card states the honest scope up front: offline, file-backed,
synthetic demo data unless the training lineage says otherwise; the
registry serves no model over a network.
"""
import json


def _fmt(value):
    if value is None:
        return "not evaluated"
    if isinstance(value, float):
        return f"{value:.6f}"
    if isinstance(value, (dict, list)):
        return "`" + json.dumps(value, sort_keys=True) + "`"
    return str(value)


def generate_model_card(record, artifact=None):
    """Render a Markdown model card for one registry record dict."""
    name, version = record["name"], record["version"]
    kind = record.get("model_kind") or (
        (artifact or {}).get("model", {}).get("kind", "unknown"))
    metrics = record.get("metrics") or {}
    calibration = record.get("calibration") or {}
    fairness = record.get("fairness")
    schema = record.get("schema") or {}
    features = [f["name"] for f in schema.get("features", [])]
    hyper = record.get("hyperparameters")
    if hyper is None and artifact:
        hyper = artifact.get("model", {}).get("hyperparameters")
    lines = [
        f"# Model card: {name} {version}",
        "",
        f"- **Model kind:** `{kind}` (from-scratch, standard library only)",
        f"- **Registry state:** {record.get('state', 'unknown')}",
        f"- **Run:** `{record.get('run_id', 'unknown')}`",
        f"- **Parent version:** {_fmt(record.get('parent_version'))}",
        f"- **Approvals recorded:** "
        f"{', '.join(record.get('approvals') or []) or 'none'} "
        "(recorded names, not identity verification)",
        "",
        "## Intended use and scope",
        "",
        "Offline batch scoring of files validated against the training "
        "schema, through this registry's predict path (artifact hash "
        "checked before scoring). This registry serves no model over a "
        "network, routes no live traffic, and has no auth. Demo/eval "
        "models are trained on synthetic, labeled-as-such data and must "
        "not be used for real decisions.",
        "",
        "## Training data and lineage",
        "",
        f"- **Dataset SHA-256:** `{record.get('dataset_sha256', 'unknown')}`",
        f"- **Schema:** {schema.get('name', 'unknown')} "
        f"v{schema.get('version', '?')} "
        f"(fingerprint `{record.get('schema_fingerprint', 'unknown')}`)",
        f"- **Features:** {', '.join(features) or 'unknown'}",
        f"- **Ingestion:** {_fmt(record.get('ingestion'))}",
        f"- **Model artifact SHA-256:** `{record.get('artifact_sha256', 'unknown')}`",
        f"- **Artifact file SHA-256:** "
        f"`{record.get('artifact_file_sha256', 'unknown')}`",
        f"- **Hyperparameters:** {_fmt(hyper)}",
    ]
    importances = (artifact or {}).get("model", {}).get("feature_importances")
    if importances:
        lines.append("- **Feature importances (split gain share):** "
                     + ", ".join(f"{k}={v:.4f}" for k, v in
                                 sorted(importances.items(),
                                        key=lambda kv: -kv[1])))
    lines += ["", "## Holdout metrics", "",
              "Deterministic id-hash holdout; discrimination and calibration "
              "are always reported together.", "",
              "| Metric | Value |", "|---|---|"]
    for key in ("n", "accuracy", "log_loss", "auc", "brier", "ece", "mce"):
        lines.append(f"| {key} | {_fmt(metrics.get(key))} |")
    lines += ["", f"Promotion thresholds: {_fmt(record.get('thresholds'))}", "",
              "## Calibration", ""]
    if calibration.get("reliability"):
        lines += [f"Brier {_fmt(calibration.get('brier'))}, "
                  f"ECE {_fmt(calibration.get('ece'))}, "
                  f"MCE {_fmt(calibration.get('mce'))} over "
                  f"{calibration.get('n_bins')} equal-width bins "
                  f"(n={calibration.get('n')}). Empty bins are excluded "
                  "from ECE/MCE and shown with n=0.", "",
                  "| Bin | Range | n | Mean predicted | Observed rate | Gap |",
                  "|---|---|---|---|---|---|"]
        for b in calibration["reliability"]:
            lines.append(
                f"| {b['bin']} | [{b['lower']:.2f}, {b['upper']:.2f}) "
                f"| {b['n']} | {_fmt(b['mean_predicted'])} "
                f"| {_fmt(b['observed_rate'])} | {_fmt(b['gap'])} |")
    else:
        lines.append("Not evaluated for this record (no reliability table "
                     "persisted). Brier/ECE/MCE above are still reported "
                     "when present in holdout metrics.")
    lines += ["", "## Fairness slices", ""]
    if fairness:
        lines += [f"Slice feature `{fairness['slice_feature']}` split at "
                  f"{_fmt(fairness['split_value'])} (decision threshold "
                  f"{fairness['threshold']}). {fairness['note']}; this "
                  "proves the arithmetic on the evaluated rows, not that "
                  "any real population is treated fairly.", "",
                  "| Slice | n | Base rate | Selection rate | TPR | FPR "
                  "| Accuracy | Insufficient data |",
                  "|---|---|---|---|---|---|---|---|"]
        for slice_name, s in fairness["slices"].items():
            lines.append(
                f"| {slice_name} | {s['n']} | {_fmt(s['base_rate'])} "
                f"| {_fmt(s['selection_rate'])} | {_fmt(s['tpr'])} "
                f"| {_fmt(s['fpr'])} | {_fmt(s['accuracy'])} "
                f"| {s['insufficient_data']} |")
        lines += ["", "Disparities (absolute differences): "
                  + _fmt(fairness.get("disparities"))]
        if fairness.get("insufficient_data"):
            lines.append("At least one slice is below the minimum slice "
                         "size; do not quote its disparities as a finding.")
    else:
        lines.append("Not evaluated for this record. Absence of a fairness "
                     "section is not evidence of fairness.")
    lines += [
        "", "## Limitations", "",
        "- Single-host, single-writer file store; no serving, auth, or "
        "live-traffic evaluation. Canary traffic is an offline labeled file.",
        "- Holdout metrics cannot detect label poisoning or distribution "
        "shift; promotion relies on canary comparison and drift checks.",
        "- Calibration/fairness numbers describe the evaluated rows only "
        "and degrade under drift; re-evaluate on current labeled data.",
        "- Approval is a recorded name string, not identity verification.",
        "",
    ]
    return "\n".join(lines)
