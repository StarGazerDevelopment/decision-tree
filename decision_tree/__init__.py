"""Zero-dependency decision tree (stdlib only)."""
from .tree import (  # noqa: F401
    DecisionTree,
    DecisionTreeError,
    accuracy,
    entropy,
    gini,
)

__version__ = "1.0.0"
