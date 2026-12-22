"""Deterministic models from scratch (stdlib only) + honest metrics.

Three model kinds share one contract — ``train`` / ``predict_proba`` /
``to_dict`` / ``from_dict`` / ``artifact_sha256`` — so the registry pipeline
trains, registers, canaries, and predicts with any of them identically:

- ``logistic_regression``: full-batch gradient descent on standardized
  features, fixed iteration count, no randomness.
- ``mlp``: one-hidden-layer neural network (tanh hidden units, sigmoid
  output) trained by full-batch backpropagation. Weight init is seeded
  (``random.Random(seed)``, Xavier-uniform), so the same rows + seed give
  byte-identical weights; there is no other randomness in training.
- ``gradient_boosting``: gradient-boosted regression trees for log-loss
  (Newton leaf values), exact greedy split search over deterministic
  quantile candidate thresholds, depth/min-leaf/learning-rate bounded.

Same training rows always produce byte-identical artifacts, so the artifact
hash in lineage actually means something. Holdout splitting is by SHA-256
of the row id, so train/holdout membership is stable across runs and
machines and cannot leak through row ordering.
"""
import hashlib, json, math, random

from .analysis import calibration_metrics


def _sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def split_holdout(rows, holdout_mod=5):
    """Deterministic ~20% holdout keyed on row id hash (not row order)."""
    train, holdout = [], []
    for row in rows:
        bucket = int(hashlib.sha256(str(row["id"]).encode()).hexdigest()[:8], 16)
        (holdout if bucket % holdout_mod == 0 else train).append(row)
    return train, holdout


class _BaseModel:
    kind = None
    hyperparameters = {}

    def artifact_bytes(self):
        return json.dumps(self.to_dict(), sort_keys=True,
                          separators=(",", ":")).encode()

    @property
    def artifact_sha256(self):
        return hashlib.sha256(self.artifact_bytes()).hexdigest()


def _standardize(rows, feature_names):
    n = len(rows)
    means, stds = [], []
    for f in feature_names:
        col = [row[f] for row in rows]
        mu = sum(col) / n
        var = sum((v - mu) ** 2 for v in col) / n
        means.append(mu)
        stds.append(math.sqrt(var) or 1.0)  # constant feature: unit scale
    X = [[(row[f] - means[j]) / stds[j] for j, f in enumerate(feature_names)]
         for row in rows]
    return X, means, stds


def _check_train_rows(rows, feature_names):
    if len(rows) < 10:
        raise ValueError("need at least 10 training rows")
    if not feature_names:
        raise ValueError("need at least one feature")


def _bounded(name, value, lo, hi):
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or not math.isfinite(value) or not lo <= value <= hi:
        raise ValueError(f"{name} must be in [{lo}, {hi}], got {value!r}")
    return value


class LogisticModel(_BaseModel):
    kind = "logistic_regression"

    def __init__(self, feature_names, weights, bias, means, stds,
                 hyperparameters=None):
        self.feature_names = list(feature_names)
        self.weights, self.bias = list(weights), float(bias)
        self.means, self.stds = list(means), list(stds)
        self.hyperparameters = dict(hyperparameters or {})

    @classmethod
    def train(cls, rows, feature_names, label_field="label",
              lr=0.5, iterations=300, l2=1e-4):
        _check_train_rows(rows, feature_names)
        _bounded("lr", lr, 1e-6, 10.0)
        _bounded("iterations", iterations, 1, 100_000)
        _bounded("l2", l2, 0.0, 10.0)
        n, d = len(rows), len(feature_names)
        X, means, stds = _standardize(rows, feature_names)
        y = [row[label_field] for row in rows]
        w, b = [0.0] * d, 0.0
        for _ in range(iterations):
            grad_w, grad_b = [0.0] * d, 0.0
            for xi, yi in zip(X, y):
                err = _sigmoid(sum(wj * xj for wj, xj in zip(w, xi)) + b) - yi
                for j in range(d):
                    grad_w[j] += err * xi[j]
                grad_b += err
            for j in range(d):
                w[j] -= lr * (grad_w[j] / n + l2 * w[j])
            b -= lr * grad_b / n
        return cls(feature_names, w, b, means, stds,
                   {"lr": lr, "iterations": iterations, "l2": l2})

    def predict_proba(self, row):
        z = self.bias + sum(
            w * (row[f] - mu) / sd
            for w, f, mu, sd in zip(self.weights, self.feature_names,
                                    self.means, self.stds))
        return _sigmoid(z)

    def to_dict(self):
        return {"kind": self.kind, "feature_names": self.feature_names,
                "weights": self.weights, "bias": self.bias,
                "means": self.means, "stds": self.stds,
                "hyperparameters": self.hyperparameters}

    @classmethod
    def from_dict(cls, d):
        if d.get("kind") != cls.kind:
            raise ValueError(f"unknown model kind {d.get('kind')!r}")
        return cls(d["feature_names"], d["weights"], d["bias"], d["means"],
                   d["stds"], d.get("hyperparameters"))


def evaluate(model, rows, label_field="label"):
    """Accuracy, log-loss, rank AUC, and calibration (Brier/ECE/MCE) on
    labeled rows. No cherry-picking: all are always reported together."""
    if not rows:
        raise ValueError("cannot evaluate on zero rows")
    probs = [model.predict_proba(row) for row in rows]
    labels = [row[label_field] for row in rows]
    correct = sum(1 for p, y in zip(probs, labels) if (p >= 0.5) == bool(y))
    eps = 1e-15
    logloss = -sum(y * math.log(min(max(p, eps), 1 - eps))
                   + (1 - y) * math.log(min(max(1 - p, eps), 1 - eps))
                   for p, y in zip(probs, labels)) / len(rows)
    metrics = {"n": len(rows), "accuracy": correct / len(rows),
               "log_loss": logloss, "auc": _auc(probs, labels)}
    # Calibration always travels with discrimination: a model can rank
    # perfectly (AUC 1.0) while its probabilities are meaningless.
    metrics.update(calibration_metrics(probs, labels))
    return metrics


def _auc(probs, labels):
    pos = [p for p, y in zip(probs, labels) if y == 1]
    neg = [p for p, y in zip(probs, labels) if y == 0]
    if not pos or not neg:
        return None  # undefined for a single class; say so, don't invent 0.5
    wins = sum(1.0 if p > q else 0.5 if p == q else 0.0 for p in pos for q in neg)
    return wins / (len(pos) * len(neg))


class MLPModel(_BaseModel):
    """One-hidden-layer MLP: tanh hidden units, sigmoid output, full-batch
    backpropagation on standardized features. Deterministic: seeded
    Xavier-uniform init is the only randomness, and the seed is recorded in
    the artifact hyperparameters."""

    kind = "mlp"

    def __init__(self, feature_names, hidden_weights, hidden_biases,
                 output_weights, output_bias, means, stds,
                 hyperparameters=None):
        self.feature_names = list(feature_names)
        self.hidden_weights = [list(r) for r in hidden_weights]  # [hidden][in]
        self.hidden_biases = list(hidden_biases)
        self.output_weights = list(output_weights)
        self.output_bias = float(output_bias)
        self.means, self.stds = list(means), list(stds)
        self.hyperparameters = dict(hyperparameters or {})
        h, d = len(self.hidden_biases), len(self.feature_names)
        if not h or len(self.hidden_weights) != h \
                or any(len(r) != d for r in self.hidden_weights) \
                or len(self.output_weights) != h \
                or len(self.means) != d or len(self.stds) != d:
            raise ValueError("inconsistent MLP weight shapes")

    @classmethod
    def train(cls, rows, feature_names, label_field="label", hidden_units=8,
              lr=0.5, epochs=400, l2=1e-4, seed=42):
        _check_train_rows(rows, feature_names)
        _bounded("hidden_units", hidden_units, 1, 64)
        _bounded("lr", lr, 1e-6, 10.0)
        _bounded("epochs", epochs, 1, 20_000)
        _bounded("l2", l2, 0.0, 10.0)
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("seed must be an int")
        n, d, h = len(rows), len(feature_names), int(hidden_units)
        X, means, stds = _standardize(rows, feature_names)
        y = [row[label_field] for row in rows]
        rng = random.Random(seed)
        lim1 = math.sqrt(6.0 / (d + h))
        W1 = [[rng.uniform(-lim1, lim1) for _ in range(d)] for _ in range(h)]
        b1 = [0.0] * h
        lim2 = math.sqrt(6.0 / (h + 1))
        W2 = [rng.uniform(-lim2, lim2) for _ in range(h)]
        b2 = 0.0
        for _ in range(int(epochs)):
            gW1 = [[0.0] * d for _ in range(h)]
            gb1, gW2, gb2 = [0.0] * h, [0.0] * h, 0.0
            for xi, yi in zip(X, y):
                hidden = [math.tanh(b1[k] + sum(W1[k][j] * xi[j]
                                                 for j in range(d)))
                          for k in range(h)]
                err = _sigmoid(b2 + sum(W2[k] * hidden[k]
                                        for k in range(h))) - yi
                for k in range(h):
                    gW2[k] += err * hidden[k]
                    delta = err * W2[k] * (1.0 - hidden[k] ** 2)
                    gb1[k] += delta
                    for j in range(d):
                        gW1[k][j] += delta * xi[j]
                gb2 += err
            for k in range(h):
                W2[k] -= lr * (gW2[k] / n + l2 * W2[k])
                b1[k] -= lr * gb1[k] / n
                for j in range(d):
                    W1[k][j] -= lr * (gW1[k][j] / n + l2 * W1[k][j])
            b2 -= lr * gb2 / n
        return cls(feature_names, W1, b1, W2, b2, means, stds,
                   {"hidden_units": h, "lr": lr, "epochs": int(epochs),
                    "l2": l2, "seed": seed, "activation": "tanh"})

    def predict_proba(self, row):
        x = [(row[f] - mu) / sd for f, mu, sd in
             zip(self.feature_names, self.means, self.stds)]
        z = self.output_bias
        for k, weights in enumerate(self.hidden_weights):
            z += self.output_weights[k] * math.tanh(
                self.hidden_biases[k]
                + sum(w * xj for w, xj in zip(weights, x)))
        return _sigmoid(z)

    def to_dict(self):
        return {"kind": self.kind, "feature_names": self.feature_names,
                "hidden_weights": self.hidden_weights,
                "hidden_biases": self.hidden_biases,
                "output_weights": self.output_weights,
                "output_bias": self.output_bias,
                "means": self.means, "stds": self.stds,
                "hyperparameters": self.hyperparameters}

    @classmethod
    def from_dict(cls, d):
        if d.get("kind") != cls.kind:
            raise ValueError(f"unknown model kind {d.get('kind')!r}")
        return cls(d["feature_names"], d["hidden_weights"], d["hidden_biases"],
                   d["output_weights"], d["output_bias"], d["means"],
                   d["stds"], d.get("hyperparameters"))


def _tree_predict(node, x):
    while "value" not in node:
        node = node["left"] if x[node["feature"]] <= node["threshold"] \
            else node["right"]
    return node["value"]


class GradientBoostingModel(_BaseModel):
    """Gradient-boosted regression trees for binary log-loss, from scratch.

    Each tree fits the residuals (y - p) by exact greedy split search:
    candidate thresholds are deterministic quantiles of each feature, the
    split minimizing residual SSE wins, ties break to the first candidate
    (feature order, then threshold order) so training is byte-deterministic.
    Leaf values are the Newton step sum(r) / sum(p(1-p)), clipped to
    [-4, 4] so a pure leaf cannot emit an infinite log-odds. Raw features
    are used (trees are scale-invariant); no standardization is stored.
    """

    kind = "gradient_boosting"
    _LEAF_CLIP = 4.0

    def __init__(self, feature_names, init_log_odds, trees,
                 feature_importances=None, hyperparameters=None):
        self.feature_names = list(feature_names)
        self.init_log_odds = float(init_log_odds)
        self.trees = trees
        self.feature_importances = dict(feature_importances or {})
        self.hyperparameters = dict(hyperparameters or {})

    @classmethod
    def train(cls, rows, feature_names, label_field="label",
              n_estimators=80, lr=0.1, max_depth=2, min_leaf=10,
              max_thresholds=16):
        _check_train_rows(rows, feature_names)
        _bounded("n_estimators", n_estimators, 1, 500)
        _bounded("lr", lr, 1e-6, 1.0)
        _bounded("max_depth", max_depth, 1, 4)
        _bounded("min_leaf", min_leaf, 1, 10_000)
        _bounded("max_thresholds", max_thresholds, 2, 64)
        X = [[row[f] for f in feature_names] for row in rows]
        y = [row[label_field] for row in rows]
        base = min(max(sum(y) / len(y), 1e-6), 1 - 1e-6)
        init = math.log(base / (1 - base))
        scores = [init] * len(rows)
        gains = [0.0] * len(feature_names)
        trees = []
        for _ in range(int(n_estimators)):
            probs = [_sigmoid(s) for s in scores]
            residuals = [yi - p for yi, p in zip(y, probs)]
            tree = cls._fit_tree(X, residuals, probs, list(range(len(rows))),
                                 0, int(max_depth), int(min_leaf),
                                 int(max_thresholds), gains)
            trees.append(tree)
            for i, xi in enumerate(X):
                scores[i] += lr * _tree_predict(tree, xi)
        total_gain = sum(gains)
        importances = {f: (gains[j] / total_gain if total_gain else 0.0)
                       for j, f in enumerate(feature_names)}
        return cls(feature_names, init, trees, importances,
                   {"n_estimators": int(n_estimators), "lr": lr,
                    "max_depth": int(max_depth), "min_leaf": int(min_leaf),
                    "max_thresholds": int(max_thresholds)})

    @classmethod
    def _fit_tree(cls, X, residuals, probs, idx, depth, max_depth,
                  min_leaf, max_thresholds, gains):
        def leaf(idxs):
            num = sum(residuals[i] for i in idxs)
            den = sum(probs[i] * (1 - probs[i]) for i in idxs)
            value = num / den if den > 1e-12 else 0.0
            return {"value": max(-cls._LEAF_CLIP, min(cls._LEAF_CLIP, value))}

        if depth >= max_depth or len(idx) < 2 * min_leaf:
            return leaf(idx)
        total = sum(residuals[i] for i in idx)
        total_sq = sum(residuals[i] ** 2 for i in idx)
        parent_sse = total_sq - total ** 2 / len(idx)
        best = None  # (sse, feature, threshold, left_idx, right_idx)
        for j in range(len(X[0])):
            ordered = sorted(idx, key=lambda i: X[i][j])
            # Candidate split positions: deterministic quantiles of the
            # sorted column, only where the feature value actually changes.
            positions = sorted({int(len(ordered) * q / (max_thresholds + 1))
                                for q in range(1, max_thresholds + 1)})
            prefix, prefix_sq = 0.0, 0.0
            cursor = 0
            for pos in positions:
                while cursor < pos:
                    r = residuals[ordered[cursor]]
                    prefix += r
                    prefix_sq += r * r
                    cursor += 1
                if pos < min_leaf or len(ordered) - pos < min_leaf:
                    continue
                if X[ordered[pos - 1]][j] == X[ordered[pos]][j]:
                    continue
                right_sum, right_sq = total - prefix, total_sq - prefix_sq
                sse = (prefix_sq - prefix ** 2 / pos) \
                    + (right_sq - right_sum ** 2 / (len(ordered) - pos))
                if best is None or sse < best[0] - 1e-12:
                    threshold = (X[ordered[pos - 1]][j]
                                 + X[ordered[pos]][j]) / 2
                    best = (sse, j, threshold, ordered[:pos], ordered[pos:])
        if best is None or parent_sse - best[0] <= 1e-12:
            return leaf(idx)
        sse, j, threshold, left_idx, right_idx = best
        gains[j] += parent_sse - sse
        return {"feature": j, "threshold": threshold,
                "left": cls._fit_tree(X, residuals, probs, left_idx,
                                      depth + 1, max_depth, min_leaf,
                                      max_thresholds, gains),
                "right": cls._fit_tree(X, residuals, probs, right_idx,
                                       depth + 1, max_depth, min_leaf,
                                       max_thresholds, gains)}

    def predict_proba(self, row):
        x = [row[f] for f in self.feature_names]
        lr = self.hyperparameters.get("lr", 0.1)
        return _sigmoid(self.init_log_odds
                        + lr * sum(_tree_predict(t, x) for t in self.trees))

    def to_dict(self):
        return {"kind": self.kind, "feature_names": self.feature_names,
                "init_log_odds": self.init_log_odds, "trees": self.trees,
                "feature_importances": self.feature_importances,
                "hyperparameters": self.hyperparameters}

    @classmethod
    def from_dict(cls, d):
        if d.get("kind") != cls.kind:
            raise ValueError(f"unknown model kind {d.get('kind')!r}")
        return cls(d["feature_names"], d["init_log_odds"], d["trees"],
                   d.get("feature_importances"), d.get("hyperparameters"))


MODEL_KINDS = {cls.kind: cls for cls in
               (LogisticModel, MLPModel, GradientBoostingModel)}


def train_model(kind, rows, feature_names, label_field="label", params=None):
    """Train any registered model kind through the one shared contract."""
    cls = MODEL_KINDS.get(kind)
    if cls is None:
        raise ValueError(f"unknown model kind {kind!r}; "
                         f"expected one of {sorted(MODEL_KINDS)}")
    try:
        return cls.train(rows, feature_names, label_field=label_field,
                         **(params or {}))
    except TypeError as exc:
        raise ValueError(f"bad hyperparameters for {kind}: {exc}") from exc


def model_from_dict(d):
    """Rebuild any model kind from its artifact dict; unknown kinds refuse."""
    cls = MODEL_KINDS.get(d.get("kind")) if isinstance(d, dict) else None
    if cls is None:
        raise ValueError(f"unknown model kind "
                         f"{d.get('kind') if isinstance(d, dict) else d!r}")
    return cls.from_dict(d)
