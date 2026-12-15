import shutil
from pathlib import Path

import pytest

PRACTICE = Path(__file__).resolve().parent.parent / "examples" / "practice_repo"


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A fresh copy of the practice repo for each test."""
    dest = tmp_path / "repo"
    shutil.copytree(PRACTICE, dest, ignore=shutil.ignore_patterns("tests", "__pycache__"))
    return dest
