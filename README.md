# decision-tree

Zero-dependency **decision tree** (Python 3.8+ stdlib only): CART/Gini-split
trees built greedily from a feature matrix, with pruning constraints, node
depth tracking, prediction and probability outputs, feature importances,
persistence, evaluation metrics, and a CLI.

## Usage

```bash
python -m decision_tree train --data train.jsonl --out model.json
python -m decision_tree predict --model model.json --rows 'x=1.5,y=2.1'
python -m decision_tree evaluate --data test.jsonl --model model.json
```

```python
from decision_tree import DecisionTree

model = DecisionTree(max_depth=5, min_samples_split=2).fit(X, y)
model.predict([[1.5, 2.1]])
model.feature_importances()  # per-feature impurity reduction
```

## API

- **`DecisionTree(max_depth=None, min_samples_split=2)`**:
  - `fit(X, y)` builds a Gini-based tree:
    - Start with all samples in one leaf labelled with the majority class.
    - Repeatedly split a node with at least `min_samples_split` samples into
      two children by the split that maximises the Gini impurity decrease,
      breaking ties by the lowest feature index and the first candidate
      threshold.
    - Split candidates: for each feature, sort unique threshold values
      (midpoints between distinct values, or each distinct value) and split
      so that both sides have ≥1 sample and ≥1 class on each side... (see
      implementation: both children must be non-empty and each child's
      Gini must strictly decrease).
  - `predict(X)` returns the majority label at the leaf.
  - `predict_proba(X)` returns the leaf's class distribution (normalized).
  - `feature_importances()` returns per-feature total impurity decrease
    (only features actually used are non-zero).
  - `tree_structure()` returns a nested dict representation.
  - `save(path)` / `load(path)` plain JSON; `load` validates version and
    required keys.

## Data

- `X`: list of rows (list of float/str values, consistent length).
- `y`: list of labels (any hashable, typically strings).
- Validation: same length, at least one sample, exactly one leaf when no
  valid split exists (no `ValueError` on empty).

## Metrics

- `accuracy(y_true, y_pred)`, `gini(y)`, `entropy(y)`.

## Honest scope

- Gini (equivalently information gain) greedy induction — not CART's
  variance reduction, no bootstrap, no cost matrices, no ensemble, no
  pruning heuristics beyond max_depth/min_samples_split.
- Splits are axis-aligned on feature values only (no arbitrary predicates).
- Greedy Gini cannot split XOR at the root (each candidate split is 50/50),
  so even a deep tree stays at chance level (documented test).
- `predict_proba` is the training-set leaf distribution, not calibrated.
- Feature importances only count impurity reduction; ties and ordering are
  deterministic (feature index).

## Tests

```bash
python -m unittest discover -s tests -v
```

Tests cover a separable 1-D problem (perfect accuracy), XOR (cannot fit
perfectly), tie-breaking, max_depth/min_samples_split behaviour, impurity
improvement vs a constant tree, predict/predict_proba leaf distribution,
feature importances, save/load round-trip and malformed rejection, metrics
(accuracy, gini, entropy), dataset validation errors, and the CLI
(train/predict/evaluate, `--max-depth`, `--json`, exit codes).

## License

MIT
