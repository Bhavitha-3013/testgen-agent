"""Turn pytest-json-report and pytest-cov JSON files into one structured result.

The agent gets `TestReport.for_agent()`: a summary line like
"5 passed, 2 failed, coverage 63%", each failure's error, and which lines
are still not covered.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

MAX_FAILURE_CHARS = 1_200
MAX_FAILURES_SHOWN = 8

# pytest exit codes
EXIT_OK, EXIT_TESTS_FAILED, EXIT_INTERRUPTED, EXIT_INTERNAL, EXIT_USAGE, EXIT_NO_TESTS = range(6)


@dataclass
class Failure:
    test: str      # pytest node id, e.g. tests/test_calc.py::test_divide
    outcome: str   # "failed" or "error"
    message: str   # trimmed error text


@dataclass
class FileCoverage:
    path: str
    percent: float
    missing_lines: list[int]
    executed_lines: list[int] = field(default_factory=list)
    # line -> test contexts that ran it (only when run with contexts=True)
    contexts: dict[int, list[str]] = field(default_factory=dict)

    @property
    def statements(self) -> int:
        return len(self.missing_lines) + len(self.executed_lines)


@dataclass
class TestReport:
    __test__ = False  # not a pytest test class

    exit_code: int
    passed: int = 0
    failed: int = 0
    errors: int = 0
    skipped: int = 0
    duration: float = 0.0
    failures: list[Failure] = field(default_factory=list)
    coverage_percent: float | None = None
    files: list[FileCoverage] = field(default_factory=list)
    output: str = ""        # raw pytest console output (trimmed)
    timed_out: bool = False
    sandbox: str = "local"

    @property
    def total(self) -> int:
        return self.passed + self.failed + self.errors + self.skipped

    @property
    def ok(self) -> bool:
        return self.exit_code == EXIT_OK and not self.timed_out

    def summary(self) -> str:
        if self.timed_out:
            return "tests timed out"
        if self.total == 0:
            reason = "collection error" if self.exit_code in (EXIT_INTERRUPTED, EXIT_USAGE,
                                                               EXIT_INTERNAL) else "no tests found"
            return f"0 tests ran ({reason})"
        parts = [f"{self.passed} passed"]
        if self.failed:
            parts.append(f"{self.failed} failed")
        if self.errors:
            parts.append(f"{self.errors} errors")
        if self.skipped:
            parts.append(f"{self.skipped} skipped")
        text = ", ".join(parts)
        if self.coverage_percent is not None:
            text += f", coverage {self.coverage_percent:.0f}%"
        return text

    def for_agent(self, focus: set[str] | None = None) -> str:
        """Text for the model. `focus` limits per-file coverage to those source files."""
        lines = [f"Result: {self.summary()}  (exit_code {self.exit_code}, ran in {self.sandbox})"]
        if self.failures:
            lines.append("\nFailures:")
            for f in self.failures[:MAX_FAILURES_SHOWN]:
                lines.append(f"- {f.test} [{f.outcome}]\n{_indent(f.message)}")
            if len(self.failures) > MAX_FAILURES_SHOWN:
                lines.append(f"... and {len(self.failures) - MAX_FAILURES_SHOWN} more")
        files = [f for f in self.files if focus is None or f.path in focus]
        if files:
            lines.append("\nCoverage of source files:")
            for fc in files:
                missing = _ranges(fc.missing_lines) or "none"
                lines.append(f"- {fc.path}: {fc.percent:.0f}% (lines not covered: {missing})")
        if self.total == 0 or self.timed_out:
            lines.append("\npytest output:\n" + self.output)
        return "\n".join(lines)


def _indent(text: str) -> str:
    return "\n".join("    " + line for line in text.splitlines())


def _trim(text: str, limit: int = MAX_FAILURE_CHARS) -> str:
    text = text.strip()
    return text if len(text) <= limit else "...\n" + text[-limit:]


def _ranges(numbers: list[int]) -> str:
    """[1,2,3,7,9,10] -> '1-3, 7, 9-10'"""
    out, start, prev = [], None, None
    for n in sorted(numbers):
        if start is None:
            start = prev = n
        elif n == prev + 1:
            prev = n
        else:
            out.append(f"{start}-{prev}" if start != prev else str(start))
            start = prev = n
    if start is not None:
        out.append(f"{start}-{prev}" if start != prev else str(start))
    return ", ".join(out)


def parse_reports(out_dir: Path, exit_code: int, output: str, timed_out: bool = False,
                  sandbox: str = "local") -> TestReport:
    report = TestReport(exit_code=exit_code, output=output, timed_out=timed_out, sandbox=sandbox)

    json_path = out_dir / "report.json"
    if json_path.is_file():
        data = json.loads(json_path.read_text(encoding="utf-8"))
        summary = data.get("summary", {})
        report.passed = summary.get("passed", 0) + summary.get("xpassed", 0)
        report.failed = summary.get("failed", 0)
        report.errors = summary.get("error", 0)
        report.skipped = summary.get("skipped", 0) + summary.get("xfailed", 0)
        report.duration = round(data.get("duration", 0.0), 2)
        for test in data.get("tests", []):
            if test.get("outcome") not in ("failed", "error"):
                continue
            message = ""
            for stage in ("setup", "call", "teardown"):
                info = test.get(stage) or {}
                if info.get("outcome") in ("failed", "error") or info.get("longrepr"):
                    message = info.get("longrepr") or (info.get("crash") or {}).get("message", "")
                    if message:
                        break
            report.failures.append(Failure(test["nodeid"], test["outcome"], _trim(message)))
        # import errors etc. happen while collecting, before any test runs
        for collector in data.get("collectors", []):
            if collector.get("outcome") == "failed":
                report.errors += 1
                report.failures.append(Failure(collector.get("nodeid") or "(collection)", "error",
                                               _trim(collector.get("longrepr", ""))))

    cov_path = out_dir / "coverage.json"
    if cov_path.is_file():
        cov = json.loads(cov_path.read_text(encoding="utf-8"))
        report.coverage_percent = round(cov.get("totals", {}).get("percent_covered", 0.0), 1)
        for path, info in sorted(cov.get("files", {}).items()):
            report.files.append(FileCoverage(
                path.replace("\\", "/"),
                round(info.get("summary", {}).get("percent_covered", 0.0), 1),
                info.get("missing_lines", []),
                info.get("executed_lines", []),
                {int(k): v for k, v in (info.get("contexts") or {}).items()},
            ))
    return report
