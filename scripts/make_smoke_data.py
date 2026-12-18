"""Create the tiny random teacher and synthetic caches used by the smoke run.

    SMOKE_DIR=/tmp/ed_smoke python scripts/make_smoke_data.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from edgediffus.data.synthetic import tiny_args, write_synthetic_cache, write_tiny_teacher  # noqa: E402


def main() -> None:
    root = os.environ.get("SMOKE_DIR")
    if not root:
        sys.exit("set SMOKE_DIR")
    paths = write_tiny_teacher(os.path.join(root, "teacher"), seed=0)
    args = tiny_args()
    write_synthetic_cache(os.path.join(root, "cache", "train"), 24, args, seed=1)
    write_synthetic_cache(os.path.join(root, "cache", "val"), 8, args, seed=2)
    print(f"tiny teacher: {paths}\nsynthetic caches in {os.path.join(root, 'cache')}")


if __name__ == "__main__":
    main()
