"""Calibration and fairness-slice evaluation (stdlib only, from scratch).

Calibration: does a predicted probability of 0.8 happen ~80% of the time?
Reported as Brier score (mean squared probability error), expected
calibration error (ECE: bin-size-weighted mean |mean predicted - observed
rate| over equal-width probability bins), maximum calibration error (MCE),
and the full reliability table so no summary number hides an empty or
wildly-off bin. Empty bins are reported with n=0 and excluded from ECE/MCE;
they are never silently treated as perfectly calibrated.

Fairness slices: the same labeled rows are split into two groups by a
named feature (at its median, or a caller-supplied threshold) and each
group gets n, base rate, selection rate (predicted-positive rate at the
decision threshold), TPR, FPR, and accuracy. Disparities are reported as
absolute differences: demographic-parity difference (selection rates),
equal-opportunity difference (TPRs), and equalized-odds difference
(max of TPR/FPR differences). A rate whose denominator is zero (e.g. TPR
in a slice with no positives) is None, never invented as 0 or 1, and
slices below ``min_slice`` rows are flagged ``insufficient_data`` so a
disparity computed on a handful of rows cannot be quoted as a finding.

Honest scope: a feature-derived slice is a diagnostic grouping, not a
protected attribute. On synthetic demo data it proves the arithmetic and
the plumbing, not that any real population is treated fairly.
"""
import math


def _check_probs_labels(probs, labels):
    if len(probs) != len(labels):
        raise ValueError("probs and labels must have the same length")
    if not probs:
        raise ValueError("cannot evaluate calibration on zero rows")
    for p in probs:
        if isinstance(p, bool) or not isinstance(p, (int, float)) \
                or not math.isfinite(p) or not 0.0 <= p <= 1.0:
            raise ValueError(f"probability out of [0, 1]: {p!r}")
    for y in labels:
        if y not in (0, 1):
            raise ValueError(f"label not binary: {y!r}")


def calibration_report(probs, labels, n_bins=10):
    """Brier + ECE/MCE + reliability table over equal-width bins [0,1]."""
    _check_probs_labels(probs, labels)
    if not isinstance(n_bins, int) or isinstance(n_bins, bool) \
            or not 2 <= n_bins <= 50:
        raise ValueError("n_bins must be an int in [2, 50]")
    bins = [{"bin": i, "lower": i / n_bins, "upper": (i + 1) / n_bins,
             "n": 0, "_prob_sum": 0.0, "_pos": 0} for i in range(n_bins)]
    for p, y in zip(probs, labels):
        # p == 1.0 belongs to the last bin, not a phantom bin n_bins.
        idx = min(int(p * n_bins), n_bins - 1)
        bins[idx]["n"] += 1
        bins[idx]["_prob_sum"] += p
        bins[idx]["_pos"] += y
    n = len(probs)
    ece, mce, table = 0.0, 0.0, []
    for b in bins:
        if b["n"]:
            mean_pred = b["_prob_sum"] / b["n"]
            observed = b["_pos"] / b["n"]
            gap = abs(mean_pred - observed)
            ece += (b["n"] / n) * gap
            mce = max(mce, gap)
        else:
            mean_pred = observed = gap = None
        table.append({"bin": b["bin"], "lower": b["lower"], "upper": b["upper"],
                      "n": b["n"], "mean_predicted": mean_pred,
                      "observed_rate": observed, "gap": gap})
    brier = sum((p - y) ** 2 for p, y in zip(probs, labels)) / n
    return {"n": n, "n_bins": n_bins, "brier": brier, "ece": ece, "mce": mce,
            "reliability": table}


def calibration_metrics(probs, labels, n_bins=10):
    """Compact calibration numbers (no table) for metric records."""
    report = calibration_report(probs, labels, n_bins=n_bins)
    return {k: report[k] for k in ("brier", "ece", "mce")}


def _slice_metrics(probs, labels, threshold):
    n = len(labels)
    pos = sum(labels)
    neg = n - pos
    selected = sum(1 for p in probs if p >= threshold)
    tp = sum(1 for p, y in zip(probs, labels) if p >= threshold and y == 1)
    fp = sum(1 for p, y in zip(probs, labels) if p >= threshold and y == 0)
    correct = sum(1 for p, y in zip(probs, labels)
                  if (p >= threshold) == bool(y))
    return {
        "n": n,
        "base_rate": pos / n if n else None,
        "selection_rate": selected / n if n else None,
        "tpr": tp / pos if pos else None,
        "fpr": fp / neg if neg else None,
        "accuracy": correct / n if n else None,
    }


def _diff(a, b):
    return None if a is None or b is None else abs(a - b)


def fairness_slice_eval(model, rows, slice_feature, label_field="label",
                        threshold=0.5, split_value=None, min_slice=30):
    """Two-group slice evaluation splitting ``slice_feature`` at its median
    (or ``split_value``). Groups are ``<feature><=split`` / ``>split``.

    The slice feature is a diagnostic grouping only — see module docstring.
    """
    if not rows:
        raise ValueError("cannot evaluate fairness slices on zero rows")
    if slice_feature not in rows[0]:
        raise ValueError(f"slice feature {slice_feature!r} not present in rows")
    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold must be in (0, 1)")
    values = sorted(row[slice_feature] for row in rows)
    if split_value is None:
        mid = len(values) // 2
        split_value = values[mid] if len(values) % 2 \
            else (values[mid - 1] + values[mid]) / 2
    groups = {f"{slice_feature}<={split_value}": ([], []),
              f"{slice_feature}>{split_value}": ([], [])}
    low_key, high_key = list(groups)
    for row in rows:
        key = low_key if row[slice_feature] <= split_value else high_key
        probs, labels = groups[key]
        probs.append(model.predict_proba(row))
        labels.append(row[label_field])
    slices = {}
    for key, (probs, labels) in groups.items():
        metrics = _slice_metrics(probs, labels, threshold)
        metrics["insufficient_data"] = metrics["n"] < min_slice
        slices[key] = metrics
    low, high = slices[low_key], slices[high_key]
    tpr_diff = _diff(low["tpr"], high["tpr"])
    fpr_diff = _diff(low["fpr"], high["fpr"])
    odds = [d for d in (tpr_diff, fpr_diff) if d is not None]
    return {
        "slice_feature": slice_feature,
        "split_value": split_value,
        "threshold": threshold,
        "min_slice": min_slice,
        "note": "feature-derived diagnostic slice, not a protected attribute",
        "slices": slices,
        "disparities": {
            "demographic_parity_difference":
                _diff(low["selection_rate"], high["selection_rate"]),
            "equal_opportunity_difference": tpr_diff,
            "equalized_odds_difference": max(odds) if odds else None,
        },
        "insufficient_data": any(s["insufficient_data"] for s in slices.values()),
    }
