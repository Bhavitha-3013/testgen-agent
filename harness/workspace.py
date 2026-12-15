"""Make a working copy of a repo, optionally without its existing tests.

`--from-scratch` copies the repo without its tests, so you can measure how much
coverage the agent reaches on its own. Your original folder is never changed.
"""

from __future__ import annotations

import shutil
from datetime import datetime, timezone
from pathlib import Path

ALWAYS_SKIP = {".git", ".hg", ".venv", "venv", "env", "__pycache__", ".pytest_cache", ".tox",
               ".mypy_cache", "node_modules", "build", "dist", ".eggs", "htmlcov"}
TEST_DIRS = {"tests", "test", "testing"}
# folders and files that aren't library code (Sphinx config, examples, scripts...). They are not
# tested or measured. docs/conf.py in particular edits sys.path when imported, which can make
# tests import the wrong copy of the code.
NON_SOURCE_DIRS = {"docs", "doc", "examples", "example", "benchmarks", "bench", "scripts",
                   "tools", "ci", ".github"}
NON_SOURCE_FILES = {"setup.py", "noxfile.py", "fabfile.py", "tasks.py", "conftest.py"}


def is_test_file(name: str) -> bool:
    return (name.startswith("test_") and name.endswith(".py")) or name.endswith("_test.py") \
        or name == "conftest.py"


def make_workspace(repo: Path, dest_root: Path, without_tests: bool = True) -> Path:
    repo = repo.resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    dest = (dest_root / f"{repo.name}-{stamp}").resolve()
    n = 1
    while dest.exists():  # two copies in the same second
        n += 1
        dest = (dest_root / f"{repo.name}-{stamp}-{n}").resolve()

    def ignore(folder: str, names: list[str]) -> set[str]:
        skipped = {n for n in names if n in ALWAYS_SKIP or n.endswith(".egg-info")}
        if without_tests:
            here = Path(folder)
            skipped |= {n for n in names if (n in TEST_DIRS and (here / n).is_dir()) or is_test_file(n)}
        return skipped

    shutil.copytree(repo, dest, ignore=ignore)
    return dest
