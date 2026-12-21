"""CLI for decision-tree (stdlib only)."""
from __future__ import annotations

import argparse
import json
import sys

from decision_tree.tree import (
    DecisionTree,
    DecisionTreeError,
    accuracy,
)

# reuse dataset loader from naive-bayes? implement minimal here
import os


def _load_data(path, target="label", features=None):
    records = []
    if path.lower().endswith(".csv"):
        import csv
        with open(path, "r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None or target not in reader.fieldnames:
                raise DecisionTreeError(f"missing target column {target!r}")
            for row in reader:
                records.append(dict(row))
    else:
        with open(path, "r", encoding="utf-8-sig") as fh:
            for lineno, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise DecisionTreeError(f"{path}:{lineno}: invalid JSON: {exc}")
                if not isinstance(record, dict):
                    raise DecisionTreeError(f"{path}:{lineno}: expected object")
                records.append(record)
    if not records:
        raise DecisionTreeError("no data rows")
    if features is None:
        keys = []
        seen = set()
        for record in records:
            for key in record:
                if key != target and key not in seen:
                    seen.add(key)
                    keys.append(key)
        feature_names = sorted(keys)
    else:
        feature_names = [f.strip() for f in features.split(",") if f.strip()]
    if not feature_names:
        raise DecisionTreeError("no feature columns found")
    X, y = [], []
    for record in records:
        if target not in record:
            raise DecisionTreeError(f"missing target column {target!r}")
        row = []
        for name in feature_names:
            value = record.get(name)
            if isinstance(value, bool):
                row.append(float(value))
            elif isinstance(value, (int, float)):
                row.append(float(value))
            else:
                try:
                    row.append(float(value))
                except (TypeError, ValueError):
                    raise DecisionTreeError(f"feature {name!r} is not numeric: {value!r}")
        X.append(row)
        y.append(record[target])
    return X, y, feature_names


def build_parser():
    parser = argparse.ArgumentParser(prog="decision-tree", description="Decision tree classifier.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("train", help="Train a tree")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--target", default="label")
    p.add_argument("--features", help="comma-separated feature columns")
    p.add_argument("--max-depth", type=int)
    p.add_argument("--min-samples-split", type=int, default=2)
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("predict", help="Predict labels for JSONL/CSV rows")
    p.add_argument("--model", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--target", default="label")
    p.add_argument("--features", help="comma-separated feature columns")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("evaluate", help="Evaluate a tree on labelled data")
    p.add_argument("--data", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--target", default="label")
    p.add_argument("--features", help="comma-separated feature columns")
    p.add_argument("--json", action="store_true")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        if args.command == "train":
            X, y, names = _load_data(args.data, args.target,
                                     args.features)
            model = DecisionTree(max_depth=args.max_depth,
                                  min_samples_split=args.min_samples_split).fit(X, y)
            model.save(args.out)
            report = {"rows": len(X), "features": names, "classes": sorted(set(y)),
                      "max_depth": args.max_depth, "out": args.out}
            if args.json:
                print(json.dumps(report, ensure_ascii=False, indent=2))
            else:
                print(f"trained on {report['rows']} rows, features={names}, "
                      f"classes={report['classes']}")
                print(f"saved {args.out}")
            return 0
        if args.command == "predict":
            model = DecisionTree.load(args.model)
            X, _, _ = _load_data(args.input, args.target,
                                  args.features)
            labels = model.predict(X)
            probs = model.predict_proba(X)
            if args.json:
                print(json.dumps([{"prediction": label, "probabilities": probs[i]}
                                  for i, label in enumerate(labels)],
                                 ensure_ascii=False, indent=2))
            else:
                for label in labels:
                    print(label)
            return 0
        if args.command == "evaluate":
            model = DecisionTree.load(args.model)
            X, y, _ = _load_data(args.data, args.target, args.features)
            labels = model.predict(X)
            report = {"rows": len(X), "accuracy": accuracy(y, labels)}
            if args.json:
                print(json.dumps(report, ensure_ascii=False, indent=2))
            else:
                print(f"rows:     {report['rows']}")
                print(f"accuracy: {report['accuracy']:.4f}")
            return 0
    except (DecisionTreeError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
