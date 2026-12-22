"""Versioned feature schema: fingerprinting and breaking-change detection.

A schema is the contract between ingestion, training, and scoring. Its
fingerprint is a SHA-256 over the canonical JSON, so any contract change is
visible in lineage. ``compatibility`` classifies a proposed schema against
the one a production model was trained on: removing/renaming a feature,
changing its type, narrowing its accepted range, or changing the label
contract is *breaking* and must block promotion; purely additive optional
features and widened ranges are compatible.
"""
import hashlib, json, math

TYPES = ("float", "int", "label")


class SchemaError(ValueError):
    pass


def _canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


class FeatureSchema:
    def __init__(self, name, version, features, id_field="id", label_field="label"):
        if not name or not version:
            raise SchemaError("schema name and version required")
        if not features:
            raise SchemaError("schema needs at least one feature")
        seen = set()
        for f in features:
            fname = f.get("name")
            if not fname or fname in seen or fname in (id_field, label_field):
                raise SchemaError(f"bad or duplicate feature name: {fname!r}")
            seen.add(fname)
            if f.get("type") not in TYPES:
                raise SchemaError(f"feature {fname}: type must be one of {TYPES}")
            lo, hi = f.get("min"), f.get("max")
            for bound in (lo, hi):
                if bound is not None and (isinstance(bound, bool)
                                          or not isinstance(bound, (int, float))
                                          or not math.isfinite(bound)):
                    raise SchemaError(f"feature {fname}: bounds must be finite numbers")
            if lo is not None and hi is not None and lo > hi:
                raise SchemaError(f"feature {fname}: min > max")
        self.name, self.version = name, str(version)
        self.features = [dict(f) for f in features]
        self.id_field, self.label_field = id_field, label_field

    def to_dict(self):
        return {"name": self.name, "version": self.version,
                "id_field": self.id_field, "label_field": self.label_field,
                "features": self.features}

    @classmethod
    def from_dict(cls, d):
        if not isinstance(d, dict):
            raise SchemaError("schema must be an object")
        return cls(d.get("name"), d.get("version"), d.get("features") or [],
                   d.get("id_field", "id"), d.get("label_field", "label"))

    @property
    def fingerprint(self):
        return hashlib.sha256(_canonical(self.to_dict()).encode()).hexdigest()

    @property
    def feature_names(self):
        return [f["name"] for f in self.features]

    def expected_fields(self, labeled=True):
        fields = [self.id_field] + self.feature_names
        return fields + ([self.label_field] if labeled else [])

    def compatibility(self, other):
        """Classify `other` (proposed) against self (incumbent)."""
        breaking, compatible = [], []
        if self.id_field != other.id_field:
            breaking.append(f"id_field {self.id_field}->{other.id_field}")
        if self.label_field != other.label_field:
            breaking.append(f"label_field {self.label_field}->{other.label_field}")
        mine = {f["name"]: f for f in self.features}
        theirs = {f["name"]: f for f in other.features}
        for fname, f in mine.items():
            if fname not in theirs:
                breaking.append(f"feature removed: {fname}")
                continue
            g = theirs[fname]
            if f["type"] != g["type"]:
                breaking.append(f"feature {fname}: type {f['type']}->{g['type']}")
            for bound, narrower in (("min", lambda a, b: b > a), ("max", lambda a, b: b < a)):
                a, b = f.get(bound), g.get(bound)
                if a is not None and (b is None or narrower(a, b)):
                    # Dropping a bound widens acceptance (compatible); moving
                    # it inward rejects previously valid rows (breaking).
                    if b is None:
                        compatible.append(f"feature {fname}: {bound} bound dropped")
                    else:
                        breaking.append(f"feature {fname}: {bound} narrowed {a}->{b}")
                elif a is None and b is not None:
                    breaking.append(f"feature {fname}: {bound} bound added ({b})")
        for fname in theirs:
            if fname not in mine:
                compatible.append(f"feature added: {fname}")
        return {"breaking": breaking, "compatible_changes": compatible,
                "is_breaking": bool(breaking),
                "from_fingerprint": self.fingerprint,
                "to_fingerprint": other.fingerprint}


def coerce_value(raw, feature):
    """Strictly coerce one raw cell. Returns (value, error_reason|None).

    Rejects booleans masquerading as numbers (JSON true == 1 in Python),
    NaN/inf in any spelling, empty strings, and out-of-range values. Bad
    data is quarantined with a reason, never silently coerced to 0.
    """
    if raw is None or (isinstance(raw, str) and raw.strip() == ""):
        return None, "missing_value"
    if isinstance(raw, bool):
        return None, "boolean_not_numeric"
    ftype = feature["type"]
    try:
        if ftype == "int" or ftype == "label":
            if isinstance(raw, float) and not raw.is_integer():
                return None, "non_integer"
            value = int(str(raw).strip(), 10) if isinstance(raw, str) else int(raw)
            if isinstance(raw, str) and str(value) != raw.strip().lstrip("+"):
                # rejects "1.0", "0x10", "1e3" for int/label fields
                if raw.strip() not in (str(value), f"+{value}"):
                    return None, "non_integer"
        else:
            value = float(raw)
    except (ValueError, TypeError, OverflowError):
        return None, "not_numeric"
    if isinstance(value, float) and not math.isfinite(value):
        return None, "non_finite"
    if ftype == "label" and value not in (0, 1):
        return None, "label_not_binary"
    lo, hi = feature.get("min"), feature.get("max")
    if lo is not None and value < lo:
        return None, "below_min"
    if hi is not None and value > hi:
        return None, "above_max"
    return value, None
