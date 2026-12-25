from harness.context import build_context, find_untested, import_path, missing_dependencies
from harness.sandbox import LocalRunner
from pathlib import Path
PRACTICE_CALC = Path(__file__).resolve().parent.parent / "examples" / "practice_repo" / "calculator.py"


def test_finds_untested_functions_by_module(repo):
    (repo / "tests").mkdir()
    (repo / "tests" / "test_some.py").write_text(
        "from calculator import add, divide\n"
        "def test_add(): assert add(1, 2) == 3\n"
        "def test_divide(): assert divide(4, 2) == 2\n")
    report = LocalRunner().run(repo, ".")
    plans = {p.module: p for p in find_untested(report, repo)}
    calc = {t.qualname: t for t in plans["calculator.py"].targets}
    assert "add" not in calc                       # fully covered
    assert "divide" in calc                        # the b == 0 branch isn't covered
    assert calc["divide"].missing == [22]
    assert "slugify" in {t.qualname for t in plans["string_utils.py"].targets}
    # string_utils has nothing covered, so it comes first
    assert list(plans)[0] == "string_utils.py"


def test_context_is_small_and_marks_missing_lines(repo):
    report = LocalRunner().run(repo, ".")  # no tests at all
    plan = next(p for p in find_untested(report, repo) if p.module == "calculator.py")
    target = next(t for t in plan.targets if t.qualname == "clamp")
    text = build_context(repo, [target])
    assert "import it as `calculator`" in text
    assert "TARGET `clamp`" in text
    assert ">>  44|     return max(low" in text     # an uncovered line is marked
    assert "def divide" not in text                # unrelated functions are left out
    assert len(text) < len((repo / "calculator.py").read_text())


def test_context_includes_class_init_and_called_methods(tmp_path):
    (tmp_path / "shop.py").write_text(
        "import math\n\n"
        "def helper(x):\n    return x * 2\n\n"
        "def unrelated():\n    return 1\n\n"
        "class Cart:\n    \"\"\"A cart.\"\"\"\n\n"
        "    def __init__(self):\n        self.items = []\n\n"
        "    def _price(self, item):\n        return item['p']\n\n"
        "    def total(self):\n        return helper(sum(self._price(i) for i in self.items))\n")
    from harness.context import Target
    text = build_context(tmp_path, [Target("shop.py", "Cart.total", 18, 19, [19])])
    assert "class Cart" in text and "Cart.__init__" in text
    assert "called method `Cart._price`" in text
    assert "called function `helper`" in text
    assert "unrelated" not in text


def test_missing_dependencies(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "mod.py").write_text(
        "import os\nimport requests\nfrom pkg import x\nfrom . import y\n"
        "try:\n    import ujson\nexcept ImportError:\n    ujson = None\n")
    assert missing_dependencies(tmp_path, "mod.py") == ["requests"]


def test_import_path():
    assert import_path("tinydb/utils.py") == "tinydb.utils"
    assert import_path("tinydb/__init__.py") == "tinydb"
    assert import_path("src/pkg/mod.py") == "pkg.mod"


def test_src_layout_without_tests_is_still_found(tmp_path):
    import shutil
    (tmp_path / "src" / "pkg").mkdir(parents=True)
    shutil.copy(PRACTICE_CALC, tmp_path / "src" / "pkg" / "calc.py")
    (tmp_path / "src" / "pkg" / "__init__.py").write_text("")
    report = LocalRunner().run(tmp_path, ".")
    assert "src/pkg/calc.py" in {f.path for f in report.files}      # --cov=src
    plans = find_untested(report, tmp_path)
    assert {t.qualname for t in plans[0].targets} >= {"add", "divide", "clamp"}


def test_modules_missing_from_report_count_as_untested(repo):
    from harness.results import TestReport
    plans = find_untested(TestReport(exit_code=5), repo, expected=["calculator.py"])
    assert plans[0].module == "calculator.py"
    assert "divide" in {t.qualname for t in plans[0].targets}


def test_context_drops_helpers_before_targets(tmp_path):
    from harness.context import Target, build_context
    helper = "def helper(x):\n" + "".join(f"    x += {i}\n" for i in range(30)) + "    return x\n"
    (tmp_path / "m.py").write_text(helper + "\n\ndef target(x):\n    return helper(x) * 2\n")
    start = len(helper.splitlines()) + 3
    target = Target("m.py", "target", start, start + 1, [start + 1])
    assert "called function `helper`" in build_context(tmp_path, [target])
    small = build_context(tmp_path, [target], max_chars=300)
    assert "TARGET `target`" in small and "called function `helper`" not in small
    assert "helper code left out" in small
