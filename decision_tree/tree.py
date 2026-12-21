"""Gini-split decision tree with depth/min_samples_split constraints."""
from __future__ import annotations

import json
import math

MODEL_VERSION = 1


class DecisionTreeError(ValueError):
    pass


def _class_counts(labels):
    counts = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    return counts


def gini(labels):
    counts = _class_counts(labels)
    if not counts:
        raise DecisionTreeError("gini needs at least one label")
    n = sum(counts.values())
    return 1.0 - sum((c / n) ** 2 for c in counts.values())


def entropy(labels):
    counts = _class_counts(labels)
    if not counts:
        raise DecisionTreeError("entropy needs at least one label")
    n = sum(counts.values())
    total = 0.0
    for c in counts.values():
        p = c / n
        total -= p * math.log2(p)
    return total


def accuracy(y_true, y_pred):
    y_true, y_pred = list(y_true), list(y_pred)
    if len(y_true) != len(y_pred):
        raise DecisionTreeError("y_true and y_pred must have the same length")
    if not y_true:
        return 0.0
    return sum(1 for a, b in zip(y_true, y_pred) if a == b) / len(y_true)


class DecisionTree:
    def __init__(self, max_depth=None, min_samples_split=2):
        if max_depth is not None and max_depth < 1:
            raise DecisionTreeError("max_depth must be >= 1")
        if min_samples_split < 2:
            raise DecisionTreeError("min_samples_split must be >= 2")
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.X = None
        self.y = None
        self._root = None
        self._n_features = None
        self._fitted = False

    # ---- internal helpers -------------------------------------------------
    def _check_fitted(self):
        if not self._fitted:
            raise DecisionTreeError(
                "model is not fitted; call fit() or load() first")

    def _majority(self, labels):
        counts = _class_counts(labels)
        if not counts:
            raise DecisionTreeError("cannot take majority of empty list")
        # deterministic tie-break: sorted label order
        best_label = None
        best_count = -1
        for label in sorted(counts):
            if counts[label] > best_count:
                best_count = counts[label]
                best_label = label
        return best_label

    def _best_split(self, X, y):
        """Return (feature, threshold) or None. Maximise Gini decrease,
        ties broken by lowest feature index then lowest threshold."""
        n = len(X)
        parent_gini = gini(y)
        best_key = None
        best_split = None
        for feature in range(self._n_features):
            values = sorted({row[feature] for row in X})
            thresholds = []
            for i in range(len(values) - 1):
                mid = (values[i] + values[i + 1]) / 2.0
                if mid not in thresholds:
                    thresholds.append(mid)
            for threshold in thresholds:
                left_idx = [i for i in range(n) if X[i][feature] <= threshold]
                if not left_idx:
                    continue
                right_idx = [i for i in range(n) if i not in set(left_idx)]
                if not right_idx:
                    continue
                left_y = [y[i] for i in left_idx]
                right_y = [y[i] for i in right_idx]
                child_gini = (gini(left_y) + gini(right_y)) / 2.0
                gain = parent_gini - child_gini
                if gain <= 1e-12:
                    continue
                key = (-gain, feature, threshold)
                if best_key is None or key < best_key:
                    best_key = key
                    best_split = (feature, threshold)
        return best_split

    def _subtree_labels(self, node):
        if "feature" not in node:
            return list(node["class_counts"])
        return (self._subtree_labels(node["left"]) +
                self._subtree_labels(node["right"]))

    def _build_node(self, indices, depth=0):
        labels = [self.y[i] for i in indices]
        node = {
            "count": len(indices),
            "class_counts": _class_counts(labels),
            "majority": self._majority(labels),
        }
        if len(indices) < self.min_samples_split:
            return node
        if self.max_depth is not None and depth >= self.max_depth:
            return node
        X = [self.X[i] for i in indices]
        split = self._best_split(X, labels)
        if split is None:
            return node
        feature, threshold = split
        left_idx = [i for i in indices if self.X[i][feature] <= threshold]
        right_idx = [i for i in indices if i not in set(left_idx)]
        if not left_idx or not right_idx:
            return node
        node["feature"] = feature
        node["threshold"] = threshold
        node["left"] = self._build_node(left_idx, depth + 1)
        node["right"] = self._build_node(right_idx, depth + 1)
        return node

    # ---- fit -------------------------------------------------------------
    def fit(self, X, y):
        if not X or not y:
            raise DecisionTreeError("X and y must be non-empty")
        if len(X) != len(y):
            raise DecisionTreeError("X and y must have the same length")
        for row in X:
            if not isinstance(row, (list, tuple)):
                raise DecisionTreeError("each row must be a sequence")
        if not X[0]:
            raise DecisionTreeError("rows must have at least one feature")
        n_features = len(X[0])
        for row in X:
            if len(row) != n_features:
                raise DecisionTreeError(
                    "all rows must have the same number of features")
        self.X = [list(row) for row in X]
        self.y = list(y)
        self._n_features = n_features
        self._fitted = True
        self._root = self._build_node(list(range(len(X))))
        return self

    # ---- predict ---------------------------------------------------------
    def _traverse(self, x):
        self._check_fitted()
        node = self._root
        while "feature" in node:
            if x[node["feature"]] <= node["threshold"]:
                node = node["left"]
            else:
                node = node["right"]
        return node

    def predict_proba(self, X):
        if not self._fitted:
            raise DecisionTreeError(
                "model is not fitted; call fit() or load() first")
        results = []
        for row in X:
            if len(row) != self._n_features:
                raise DecisionTreeError("row has wrong number of features")
            node = self._traverse(row)
            counts = node["class_counts"]
            total = sum(counts.values())
            results.append({label: counts[label] / total
                            for label in sorted(counts)})
        return results

    def predict(self, X):
        self._check_fitted()
        out = []
        for row in X:
            if len(row) != self._n_features:
                raise DecisionTreeError("row has wrong number of features")
            out.append(self._traverse(row)["majority"])
        return out

    def score(self, X, y):
        predicted = self.predict(X)
        y = list(y)
        if len(predicted) != len(y):
            raise DecisionTreeError("X and y must have the same number of rows")
        return accuracy(y, predicted)

    def feature_importances(self):
        """Per-feature total Gini decrease."""
        self._check_fitted()
        importances = [0.0] * self._n_features

        def walk(node):
            if "feature" not in node:
                return
            gini_node = gini(self._subtree_labels(node))
            left_labels = self._subtree_labels(node["left"])
            right_labels = self._subtree_labels(node["right"])
            gini_left = gini(left_labels) if left_labels else 0.0
            gini_right = gini(right_labels) if right_labels else 0.0
            gain = gini_node - (gini_left + gini_right) / 2.0
            importances[node["feature"]] += gain
            walk(node["left"])
            walk(node["right"])

        walk(self._root)
        return importances

    # ---- persistence -----------------------------------------------------
    def to_dict(self):
        self._check_fitted()
        return {
            "version": MODEL_VERSION,
            "max_depth": self.max_depth,
            "min_samples_split": self.min_samples_split,
            "n_features": self._n_features,
            "root": self._root,
        }

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise DecisionTreeError("model must be a JSON object")
        for key in ("version", "root", "n_features"):
            if key not in data:
                raise DecisionTreeError(f"model is missing key: {key}")
        if data["version"] != MODEL_VERSION:
            raise DecisionTreeError(f"unsupported version: {data['version']}")
        model = cls(max_depth=data.get("max_depth"),
                     min_samples_split=data.get("min_samples_split", 2))
        model._root = data["root"]
        model._fitted = True
        if not isinstance(data["n_features"], int) or data["n_features"] < 1:
            raise DecisionTreeError("model 'n_features' must be a positive integer")
        model._n_features = data["n_features"]
        return model

    def save(self, path):
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except OSError as exc:
            raise DecisionTreeError(f"cannot read {path}: {exc}")
        except json.JSONDecodeError as exc:
            raise DecisionTreeError(f"invalid model JSON in {path}: {exc}")
        return cls.from_dict(data)
