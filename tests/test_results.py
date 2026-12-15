"""Structured results from pytest-json-report + pytest-cov (run with the local runner)."""

from harness.results import _ranges
from harness.sandbox import LocalRunner


def _write(repo, name, body):
    (repo / "tests").mkdir(exist_ok=True)
    (repo / "tests" / name).write_text(body)


def test_counts_failures_and_coverage(repo):
    _write(repo, "test_calc.py",
           "import pytest\nfrom calculator import add, divide\n"
           "def test_add(): assert add(1, 2) == 3\n"
           "def test_div(): assert divide(4, 2) == 2\n"
           "def test_wrong(): assert add(1, 1) == 3\n"
           "@pytest.mark.skip\ndef test_skip(): pass\n")
    report = LocalRunner().run(repo, "tests")
    assert (report.passed, report.failed, report.skipped) == (2, 1, 1)
    assert report.summary().startswith("2 passed, 1 failed, 1 skipped, coverage ")
    assert report.failures[0].test == "tests/test_calc.py::test_wrong"
    assert "assert 2 == 3" in report.failures[0].message
    files = {f.path: f for f in report.files}
    assert set(files) == {"calculator.py", "string_utils.py"}   # tests/ is not measured
    assert files["string_utils.py"].percent < 50
    assert 0 < report.coverage_percent < 100


def test_import_error_is_reported_not_silent(repo):
    _write(repo, "test_broken.py", "from calculator import does_not_exist\n"
                                   "def test_x(): assert does_not_exist()\n")
    report = LocalRunner().run(repo, "tests")
    assert not report.ok
    assert report.errors >= 1
    assert "does_not_exist" in report.for_agent()


def test_no_tests_found(repo):
    _write(repo, "test_empty.py", "x = 1\n")
    report = LocalRunner().run(repo, "tests")
    assert report.summary().startswith("0 tests ran")
    assert not report.ok


def test_timeout_kills_slow_tests(repo):
    _write(repo, "test_slow.py", "import time\ndef test_slow(): time.sleep(30)\n")
    report = LocalRunner(timeout=3).run(repo, "tests")
    assert report.timed_out and report.summary() == "tests timed out"


def test_line_ranges():
    assert _ranges([1, 2, 3, 7, 9, 10]) == "1-3, 7, 9-10"
    assert _ranges([]) == ""


def test_focus_limits_coverage_lines(repo):
    _write(repo, "test_calc.py", "from calculator import add\ndef test_add(): assert add(1, 2) == 3\n")
    report = LocalRunner().run(repo, "tests")
    text = report.for_agent({"calculator.py"})
    assert "calculator.py:" in text and "string_utils.py" not in text


def test_one_slow_test_is_stopped_without_killing_the_run(repo):
    import time
    _write(repo, "test_mixed.py",
           "import time\nfrom calculator import add\n"
           "def test_sleeps(): time.sleep(60)\n"
           "def test_fast(): assert add(1, 1) == 2\n")
    t0 = time.monotonic()
    report = LocalRunner(timeout=60).run(repo, "tests")
    assert time.monotonic() - t0 < 40                 # per-test limit (10 s), not 60 s
    assert not report.timed_out
    assert (report.passed, report.failed) == (1, 1)
    assert "Timeout" in report.failures[0].message
