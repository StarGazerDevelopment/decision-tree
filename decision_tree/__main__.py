"""Entry point for ``python -m decision_tree``."""
import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main() or 0)
