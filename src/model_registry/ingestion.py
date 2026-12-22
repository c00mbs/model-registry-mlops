"""File-backed ingestion with quarantine: bad rows are counted, not dropped.

Reads CSV or JSONL from disk, hashes the exact bytes ingested, validates
every row against a :class:`FeatureSchema`, and returns accepted rows plus
a quarantine report (reason histogram + per-row reasons, capped). Dataset
-level gates then check the accepted set for adversarial shapes that row
validation cannot see: duplicate ids, exact-duplicate flooding, class
collapse, constant features, and label leakage (a feature that is the
label in disguise).
"""
import csv, hashlib, io, json, math, os
from collections import Counter

from .schema import coerce_value

MAX_BYTES = 20 * 1024 * 1024
MAX_ROWS = 200_000
MAX_FIELD_CHARS = 10_000
QUARANTINE_SAMPLE = 50


class IngestionError(ValueError):
    pass


def _read_rows(path):
    size = os.path.getsize(path)
    if size == 0:
        raise IngestionError("empty file")
    if size > MAX_BYTES:
        raise IngestionError(f"file {size} bytes exceeds cap {MAX_BYTES}")
    with open(path, "rb") as fh:
        raw = fh.read()
    digest = hashlib.sha256(raw).hexdigest()
    text = raw.decode("utf-8", errors="strict")  # undecodable bytes fail loud
    if path.endswith(".jsonl"):
        rows = []
        for lineno, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                rows.append({"__parse_error__": f"line {lineno}: invalid JSON"})
                continue
            rows.append(obj if isinstance(obj, dict)
                        else {"__parse_error__": f"line {lineno}: not an object"})
        return rows, digest
    if path.endswith(".csv"):
        reader = csv.DictReader(io.StringIO(text))
        if reader.fieldnames is None:
            raise IngestionError("CSV has no header row")
        rows = []
        for row in reader:
            if None in row:  # more cells than header fields
                row = dict(row)
                row["__parse_error__"] = "extra cells beyond header"
                row.pop(None)
            rows.append(row)
        return rows, digest
    raise IngestionError("unsupported file type: expected .csv or .jsonl")


def ingest_file(path, schema, labeled=True):
    """Validate a data file against `schema`; quarantine, never silently drop."""
    raw_rows, digest = _read_rows(path)
    if len(raw_rows) > MAX_ROWS:
        raise IngestionError(f"{len(raw_rows)} rows exceeds cap {MAX_ROWS}")
    expected = set(schema.expected_fields(labeled=labeled))
    label_spec = {"name": schema.label_field, "type": "label"}
    accepted, quarantine, reasons = [], [], Counter()
    seen_ids = set()

    def reject(index, reason, row_id=None):
        reasons[reason] += 1
        if len(quarantine) < QUARANTINE_SAMPLE:
            quarantine.append({"row": index, "id": row_id, "reason": reason})

    for index, raw in enumerate(raw_rows):
        if "__parse_error__" in raw:
            reject(index, "parse_error")
            continue
        keys = set(raw)
        if keys != expected:
            reject(index, "missing_fields" if expected - keys else "extra_fields",
                   raw.get(schema.id_field))
            continue
        row_id = raw[schema.id_field]
        if row_id is None or str(row_id).strip() == "" or isinstance(row_id, bool):
            reject(index, "missing_id")
            continue
        row_id = str(row_id)
        if len(row_id) > MAX_FIELD_CHARS:
            reject(index, "field_too_long", row_id[:32])
            continue
        if row_id in seen_ids:
            reject(index, "duplicate_id", row_id)
            continue
        row, bad = {"id": row_id}, None
        for feature in schema.features:
            cell = raw[feature["name"]]
            if isinstance(cell, str) and len(cell) > MAX_FIELD_CHARS:
                bad = "field_too_long"
                break
            value, err = coerce_value(cell, feature)
            if err:
                bad = f"{feature['name']}:{err}"
                break
            row[feature["name"]] = value
        if bad is None and labeled:
            value, err = coerce_value(raw[schema.label_field], label_spec)
            if err:
                bad = f"{schema.label_field}:{err}"
            else:
                row[schema.label_field] = value
        if bad:
            reject(index, bad, row_id)
            continue
        seen_ids.add(row_id)
        accepted.append(row)

    report = {
        "path": os.path.basename(path), "sha256": digest,
        "schema": schema.name, "schema_version": schema.version,
        "schema_fingerprint": schema.fingerprint, "labeled": labeled,
        "rows_total": len(raw_rows), "rows_accepted": len(accepted),
        "rows_quarantined": sum(reasons.values()),
        "quarantine_reasons": dict(sorted(reasons.items())),
        "quarantine_sample": quarantine,
    }
    report["dataset_gates"] = dataset_gates(accepted, schema, labeled=labeled)
    return accepted, report


def dataset_gates(rows, schema, labeled=True, min_rows=50,
                  max_duplicate_ratio=0.20, min_class_ratio=0.05,
                  leakage_correlation=0.99):
    """Dataset-level adversarial gates over accepted rows."""
    gates = []
    n = len(rows)
    gates.append({"gate": "min_rows", "passed": n >= min_rows,
                  "detail": f"accepted={n} min={min_rows}"})
    if n == 0:
        return gates
    keys = [tuple(row[f] for f in schema.feature_names)
            + ((row[schema.label_field],) if labeled else ()) for row in rows]
    dup_ratio = 1 - len(set(keys)) / n
    gates.append({"gate": "duplicate_ratio", "passed": dup_ratio <= max_duplicate_ratio,
                  "detail": f"exact-duplicate ratio={dup_ratio:.3f} max={max_duplicate_ratio}"})
    for fname in schema.feature_names:
        values = [row[fname] for row in rows]
        gates.append({"gate": f"constant_feature:{fname}",
                      "passed": len(set(values)) > 1,
                      "detail": f"distinct={len(set(values))}"})
    if labeled:
        positives = sum(row[schema.label_field] for row in rows)
        ratio = min(positives, n - positives) / n
        gates.append({"gate": "class_balance", "passed": ratio >= min_class_ratio,
                      "detail": f"minority ratio={ratio:.3f} min={min_class_ratio} "
                                f"(pos={positives} neg={n - positives})"})
        labels = [row[schema.label_field] for row in rows]
        for fname in schema.feature_names:
            corr = _correlation([row[fname] for row in rows], labels)
            gates.append({"gate": f"label_leakage:{fname}",
                          "passed": abs(corr) < leakage_correlation,
                          "detail": f"|corr(feature,label)|={abs(corr):.4f} "
                                    f"max={leakage_correlation}"})
    return gates


def gates_passed(gates):
    return all(g["passed"] for g in gates)


def _correlation(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx == 0 or vy == 0:
        return 0.0
    return cov / math.sqrt(vx * vy)
