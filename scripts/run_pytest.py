"""Run the pytest suite on Databricks compute (used by the `energywise_tests` job).

    run_pytest.py <bundle_files_root> [extra pytest args]

The bundle syncs `tests/` under the root; the package itself comes from the wheel.
(`__file__` is not defined for serverless spark_python_task, hence the explicit path.)
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

if __name__ == "__main__":
    root = Path(sys.argv[1])
    sys.dont_write_bytecode = True  # workspace files are read-only for bytecode caches
    args = [str(root / "tests"), "-q", "-p", "no:cacheprovider", "-m", "not network", "-rs",
            "--rootdir", str(root), "-c", str(root / "pyproject.toml"), *sys.argv[2:]]  # fmt: skip
    code = pytest.main(args)
    if code != 0:
        raise SystemExit(code)
