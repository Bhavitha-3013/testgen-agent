"""Tool definitions and their implementations.

Each tool has a provider-neutral spec (name, description, JSON schema) and a
Python implementation. Providers translate the specs into their own format.

Safety rules (enforced here, not trusted to the model):
- Every path must stay inside the target repo.
- The agent may write only `tests/**/test_*.py` files. It can never edit source.
"""

from __future__ import annotations

import inspect
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from harness.quality import check_source, remove_tests, remove_tests_from_source, split_nodeid
from harness.results import TestReport
from harness.sandbox import LocalRunner, Runner, SandboxError

MAX_READ_CHARS = 50_000

# Other names models use for our parameters (seen from gpt-oss on Groq, among others).
ARG_ALIASES: dict[str, dict[str, str]] = {
    "list_files": {"path": "directory", "dir": "directory", "folder": "directory",
                   "directory_path": "directory"},
    "read_file": {"file": "path", "file_path": "path", "filename": "path", "start": "start_line",
                  "end": "end_line", "line_start": "start_line", "line_end": "end_line"},
    "write_test_file": {"file": "path", "file_path": "path", "filename": "path",
                        "test_file": "path", "code": "content", "text": "content",
                        "source": "content", "contents": "content"},
    "run_tests": {"file": "path", "file_path": "path", "test_path": "path", "target": "path"},
}
MAX_OUTPUT_CHARS = 6_000
MAX_LIST_ENTRIES = 300
MAX_REPAIR_ATTEMPTS = 3  # a test may fail this many times after its first failure, then it's deleted
SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "env", ".pytest_cache",
             "node_modules", ".mypy_cache", ".tox", "build", "dist"}


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON schema for the arguments


@dataclass
class ToolResult:
    call_id: str
    name: str
    content: str
    is_error: bool = False


class ToolError(Exception):
    """Raised by a tool for a problem the model should see and fix."""


def _truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n... [{len(text) - limit} chars truncated] ...\n{text[-half:]}"


@dataclass
class Toolbox:
    """The four tools the agent can use, bound to one repository."""

    repo_root: Path
    runner: Runner = field(default_factory=LocalRunner)
    max_repairs: int = MAX_REPAIR_ATTEMPTS
    files_written: list[str] = field(default_factory=list)
    last_test_run: TestReport | None = None
    existing_tests: set[str] = field(default_factory=set)   # test files present before the run
    failure_counts: dict[str, int] = field(default_factory=dict)  # "file::test" -> failed runs
    removed: list[tuple[str, str]] = field(default_factory=list)  # ("file::test", reason)
    rejected_writes: int = 0
    rejected_tests: list[tuple[str, str]] = field(default_factory=list)  # ("file::test", why)
    focus: set[str] | None = None  # source files whose coverage run_tests reports (None = all)
    max_read_chars: int = MAX_READ_CHARS  # smaller for free tiers with tiny per-minute limits
    default_test_file: str | None = None  # the file the current task asks for (if path is left out)
    read_limit: int | None = None  # reads allowed before the next write (None = no limit)
    reads_since_write: int = 0

    def __post_init__(self) -> None:
        self.repo_root = Path(self.repo_root).resolve()
        if not self.repo_root.is_dir():
            raise ValueError(f"repo not found: {self.repo_root}")
        self._impls: dict[str, Callable[..., str]] = {
            "list_files": self.list_files,
            "read_file": self.read_file,
            "write_test_file": self.write_test_file,
            "run_tests": self.run_tests,
        }
        tests_dir = self.repo_root / "tests"
        if tests_dir.is_dir():
            self.existing_tests = {self._rel(p) for p in tests_dir.rglob("*") if p.is_file()}

    # ---- specs -------------------------------------------------------------
    def specs(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                "list_files",
                "List files in the repository (or a sub-directory), recursively. "
                "Returns repo-relative paths, one per line.",
                {
                    "type": "object",
                    "properties": {
                        "directory": {
                            "type": "string",
                            "description": "Repo-relative directory. Use '.' for the repo root.",
                        }
                    },
                    "required": [],
                },
            ),
            ToolSpec(
                "read_file",
                "Read a text file from the repository. Returns the content with line numbers. "
                "Long files are cut off; pass start_line/end_line to read a part.",
                {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Repo-relative file path."},
                        "start_line": {"type": "integer", "description": "Optional first line (1-based)."},
                        "end_line": {"type": "integer", "description": "Optional last line."},
                    },
                    "required": ["path"],
                },
            ),
            ToolSpec(
                "write_test_file",
                "Create or overwrite a NEW pytest test file. The path must be inside tests/ "
                "and the file name must start with test_ and end with .py. Source files and "
                "test files that existed before this run can't be modified. Files are rejected "
                "if any test has no assertion, only trivial ones (assert True), or only checks mocks.",
                {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Repo-relative path, e.g. tests/test_calculator.py "
                                           "(defaults to the file named in your task)",
                        },
                        "content": {"type": "string", "description": "Full file content."},
                    },
                    "required": ["content"],
                },
            ),
            ToolSpec(
                "run_tests",
                "Run pytest on a test file or directory (in a sandbox). Returns how many tests passed "
                "and failed, the error for each failure, and the coverage of each source file "
                "with the line numbers that are still not covered.",
                {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Repo-relative test file or directory, e.g. tests/",
                        }
                    },
                    "required": [],
                },
            ),
        ]

    # ---- dispatch ----------------------------------------------------------
    def normalize_arguments(self, name: str, arguments: Any) -> dict[str, Any]:
        """Forgive common slips: other names for a parameter (file_path for path), and extra
        parameters the tool doesn't have (depth, recursive), which are dropped."""
        if not isinstance(arguments, dict):
            return {}
        aliases = ARG_ALIASES.get(name, {})
        allowed = set(inspect.signature(self._impls[name]).parameters)
        out: dict[str, Any] = {}
        for key, value in arguments.items():
            key = aliases.get(key, key)
            if key in allowed and key not in out:
                out[key] = value
        return out

    def execute(self, call_id: str, name: str, arguments: dict[str, Any]) -> ToolResult:
        impl = self._impls.get(name)
        if impl is None:
            return ToolResult(call_id, name, f"Unknown tool '{name}'. Tools: "
                              f"{', '.join(self._impls)}.", is_error=True)
        if isinstance(arguments, dict) and "__invalid_json__" in arguments:
            return ToolResult(call_id, name, "The arguments were not valid JSON (often because the "
                              "reply was cut off). Call the tool again; if you were writing a file, "
                              "write fewer tests per file.", is_error=True)
        arguments = self.normalize_arguments(name, arguments)
        if name in ("list_files", "read_file") and self.read_limit is not None:
            if self.reads_since_write >= self.read_limit:
                return ToolResult(call_id, name, "Read limit reached: the code you need is in your "
                                  "task. Write the test file now with write_test_file; you can read "
                                  "more after that.", is_error=True)
            self.reads_since_write += 1
        try:
            result = ToolResult(call_id, name, impl(**arguments))
            if name == "write_test_file":
                self.reads_since_write = 0
            return result
        except ToolError as exc:
            return ToolResult(call_id, name, f"Error: {exc}", is_error=True)
        except TypeError as exc:  # wrong / missing arguments from the model
            return ToolResult(call_id, name, f"Bad arguments: {exc}", is_error=True)

    # ---- helpers -----------------------------------------------------------
    def _resolve(self, rel_path: str) -> Path:
        if not isinstance(rel_path, str) or not rel_path.strip():
            raise ToolError("path must be a non-empty string")
        target = (self.repo_root / rel_path).resolve()
        if target != self.repo_root and self.repo_root not in target.parents:
            raise ToolError(f"path '{rel_path}' is outside the repository")
        return target

    def _rel(self, path: Path) -> str:
        return path.relative_to(self.repo_root).as_posix()

    # ---- tools -------------------------------------------------------------
    def list_files(self, directory: str = ".") -> str:
        base = self._resolve(directory if isinstance(directory, str) and directory.strip() else ".")
        if not base.is_dir():
            raise ToolError(f"'{directory}' is not a directory")
        entries: list[str] = []
        for root, dirs, files in os.walk(base):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.startswith("."))
            for name in sorted(files):
                if name.endswith((".pyc", ".pyo")):
                    continue
                entries.append(self._rel(Path(root) / name))
                if len(entries) >= MAX_LIST_ENTRIES:
                    entries.append(f"... (stopped at {MAX_LIST_ENTRIES} files)")
                    return "\n".join(entries)
        return "\n".join(entries) if entries else "(no files)"

    def read_file(self, path: str, start_line: int | None = None,
                  end_line: int | None = None) -> str:
        target = self._resolve(path)
        if not target.is_file():
            raise ToolError(f"file '{path}' does not exist")
        try:
            text = target.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            raise ToolError(f"'{path}' is not a UTF-8 text file") from None
        lines = text.splitlines()
        first = max(1, int(start_line or 1))
        last = min(len(lines), int(end_line or len(lines)))
        out: list[str] = []
        size = 0
        for i in range(first, last + 1):
            row = f"{i:4d} | {lines[i - 1]}"
            if size + len(row) > self.max_read_chars:
                out.append(f"... [stopped at line {i - 1} of {len(lines)} to save tokens; "
                           f"read_file with start_line={i} to see more]")
                break
            out.append(row)
            size += len(row) + 1
        return "\n".join(out) or "(empty file)"

    def write_test_file(self, path: str | None = None, content: str | None = None) -> str:
        if not isinstance(content, str) or not content.strip():
            raise ToolError("write_test_file needs `content`: the full text of the test file")
        path = path or self.default_test_file
        if not path:
            raise ToolError("write_test_file needs `path`, e.g. tests/test_module.py")
        target = self._resolve(path)
        rel = self._rel(target)
        if not rel.startswith("tests/"):
            raise ToolError("test files must be written inside tests/")
        if not (target.name.startswith("test_") and target.suffix == ".py"):
            raise ToolError("test file names must look like test_<something>.py")
        if rel in self.existing_tests:
            raise ToolError(f"{rel} is an existing test file and can't be changed; "
                            "write your tests in a new file")
        try:
            tests, issues = check_source(content)
        except SyntaxError as exc:
            self.rejected_writes += 1
            raise ToolError(f"syntax error on line {exc.lineno}: {exc.msg}. File not written.") from None
        if not tests:
            self.rejected_writes += 1
            raise ToolError("the file contains no test functions (names must start with test_)")
        note = ""
        if issues:
            self.rejected_tests += [(f"{rel}::{i.test}", i.problem) for i in issues]
            details = "\n".join(f"- {i.test}: {i.problem}" for i in issues)
            if len(issues) == len(tests):
                self.rejected_writes += 1
                raise ToolError("file NOT written, none of its tests can catch bugs:\n" + details +
                                "\nRewrite them to assert on real return values or exceptions.")
            # keep the good tests, drop only the bad ones
            content, _ = remove_tests_from_source(content, {i.test for i in issues})
            note = ("\nThese tests were REMOVED because they can't catch bugs:\n" + details +
                    "\nIf you rewrite them, assert on real return values or exceptions.")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        if rel not in self.files_written:
            self.files_written.append(rel)
        return f"Wrote {rel} ({len(tests) - len(issues)} tests).{note}"

    def run_tests(self, path: str = "tests/") -> str:
        target = self._resolve(path or "tests/")
        if not target.exists():
            raise ToolError(f"'{path}' does not exist")
        try:
            report = self.runner.run(self.repo_root, self._rel(target) or ".")
        except SandboxError as exc:
            raise ToolError(str(exc)) from None
        self.last_test_run = report
        notes = self._enforce_repair_limit(report)
        return report.for_agent(self.focus) + ("\n\n" + "\n".join(notes) if notes else "")

    def _enforce_repair_limit(self, report: TestReport) -> list[str]:
        """Count failures of the agent's own tests; delete tests that keep failing."""
        to_remove: dict[str, set[str]] = {}
        notes = []
        for failure in report.failures:
            file, test = split_nodeid(failure.test)
            if file not in self.files_written:
                continue
            key = f"{file}::{test}" if test else file
            self.failure_counts[key] = self.failure_counts.get(key, 0) + 1
            if self.failure_counts[key] > self.max_repairs:
                to_remove.setdefault(file, set()).add(test)
        for file, tests in to_remove.items():
            path = self.repo_root / file
            if not path.exists():
                continue
            if "" in tests:  # the file itself keeps failing to import
                path.unlink()
                left = 0
            else:
                left = remove_tests(path, tests)
            for test in sorted(tests):
                label = f"{file}::{test}" if test else file
                self.removed.append((label, f"still failing after {self.max_repairs} repair attempts"))
                notes.append(f"DELETED {label}: it failed {self.max_repairs + 1} times. Don't rewrite it; move on.")
            if left == 0:
                self.files_written.remove(file)
                notes.append(f"{file} had no tests left and was deleted.")
        return notes
