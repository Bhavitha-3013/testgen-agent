from harness.curator import curate
from harness.tools import Toolbox


def test_keeps_only_passing_tests_that_add_coverage(repo):
    (repo / "tests").mkdir()
    (repo / "tests" / "test_existing.py").write_text(
        "from calculator import add\n\ndef test_add():\n    assert add(1, 2) == 3\n")
    box = Toolbox(repo)
    box.write_test_file("tests/test_new.py",
                        "import pytest\nfrom calculator import add, divide\n\n"
                        "def test_add_again():\n    assert add(2, 2) == 4\n\n"          # redundant
                        "def test_divide():\n    assert divide(9, 3) == 3\n\n"          # new lines
                        "def test_divide_negative():\n    assert divide(-9, 3) == -3\n\n"  # redundant
                        "def test_divide_zero():\n    with pytest.raises(ZeroDivisionError):\n"
                        "        divide(1, 0)\n\n"                                        # new branch
                        "def test_wrong():\n    assert divide(1, 2) == 0.6\n")            # failing

    result = curate(box)

    assert sorted(result.kept) == ["tests/test_new.py::test_divide", "tests/test_new.py::test_divide_zero"]
    reasons = dict(result.removed)
    assert reasons["tests/test_new.py::test_wrong"] == "still failing at the end"
    assert reasons["tests/test_new.py::test_add_again"] == "adds no new coverage"
    assert reasons["tests/test_new.py::test_divide_negative"] == "adds no new coverage"
    assert result.final_report.ok and result.final_report.passed == 3   # 1 existing + 2 kept
    assert result.coverage_after > result.coverage_before > 0
    assert (repo / "tests" / "test_existing.py").read_text().count("def test_") == 1  # untouched


def test_no_existing_tests_means_zero_before(repo):
    box = Toolbox(repo)
    box.write_test_file("tests/test_calc.py",
                        "from calculator import add\n\ndef test_add():\n    assert add(1, 2) == 3\n")
    result = curate(box)
    assert result.coverage_before == 0
    assert result.coverage_after > 0
    assert result.kept == ["tests/test_calc.py::test_add"]


def test_all_redundant_or_failing_file_is_deleted(repo):
    box = Toolbox(repo)
    box.write_test_file("tests/test_bad.py",
                        "from calculator import add\n\ndef test_wrong():\n    assert add(1, 2) == 4\n")
    result = curate(box)
    assert not (repo / "tests" / "test_bad.py").exists()
    assert result.kept == [] and box.files_written == []
