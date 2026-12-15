"""Tool definitions and their implementations.

Each tool has a provider-neutral spec (name, description, JSON schema) and a
Python implementation. Providers translate the specs into their own format.

Safety rules (enforced here, not trusted to the model):
- Every path must stay inside the target repo.
- The agent may write only `tests/**/test_*.py` files. It can never edit source.
"""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

MAX_READ_CHARS = 50_000
MAX_OUTPUT_CHARS = 6_000
MAX_LIST_ENTRIES = 300
TEST_TIMEOUT_SECONDS = 60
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


@dataclass
class TestRun:
    __test__ = False  # not a pytest test class

    exit_code: int
    output: str

    @property
    def passed(self) -> bool:
        return self.exit_code == 0


def _truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n... [{len(text) - limit} chars truncated] ...\n{text[-half:]}"


@dataclass
class Toolbox:
    """The four tools the agent can use, bound to one repository."""

    repo_root: Path
    test_timeout: int = TEST_TIMEOUT_SECONDS
    files_written: list[str] = field(default_factory=list)
    last_test_run: TestRun | None = None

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
                    "required": ["directory"],
                    "additionalProperties": False,
                },
            ),
            ToolSpec(
                "read_file",
                "Read a text file from the repository. Returns the content with line numbers.",
                {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Repo-relative file path."}
                    },
                    "required": ["path"],
                    "additionalProperties": False,
                },
            ),
            ToolSpec(
                "write_test_file",
                "Create or overwrite a pytest test file. The path must be inside tests/ "
                "and the file name must start with test_ and end with .py. "
                "Source files can never be modified.",
                {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Repo-relative path, e.g. tests/test_calculator.py",
                        },
                        "content": {"type": "string", "description": "Full file content."},
                    },
                    "required": ["path", "content"],
                    "additionalProperties": False,
                },
            ),
            ToolSpec(
                "run_tests",
                "Run pytest on a test file or directory and return the exit code and output.",
                {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Repo-relative test file or directory, e.g. tests/",
                        }
                    },
                    "required": ["path"],
                    "additionalProperties": False,
                },
            ),
        ]

    # ---- dispatch ----------------------------------------------------------
    def execute(self, call_id: str, name: str, arguments: dict[str, Any]) -> ToolResult:
        impl = self._impls.get(name)
        if impl is None:
            return ToolResult(call_id, name, f"Unknown tool '{name}'.", is_error=True)
        try:
            return ToolResult(call_id, name, impl(**arguments))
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
        base = self._resolve(directory)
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

    def read_file(self, path: str) -> str:
        target = self._resolve(path)
        if not target.is_file():
            raise ToolError(f"file '{path}' does not exist")
        try:
            text = target.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            raise ToolError(f"'{path}' is not a UTF-8 text file") from None
        if len(text) > MAX_READ_CHARS:
            text = text[:MAX_READ_CHARS] + f"\n... [file truncated at {MAX_READ_CHARS} chars]"
        numbered = "\n".join(f"{i:4d} | {line}" for i, line in enumerate(text.splitlines(), 1))
        return numbered or "(empty file)"

    def write_test_file(self, path: str, content: str) -> str:
        target = self._resolve(path)
        rel = self._rel(target)
        if not rel.startswith("tests/"):
            raise ToolError("test files must be written inside tests/")
        if not (target.name.startswith("test_") and target.suffix == ".py"):
            raise ToolError("test file names must look like test_<something>.py")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        if rel not in self.files_written:
            self.files_written.append(rel)
        return f"Wrote {rel} ({len(content.splitlines())} lines)."

    def run_tests(self, path: str = "tests/") -> str:
        target = self._resolve(path)
        if not target.exists():
            raise ToolError(f"'{path}' does not exist")
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(self.repo_root), env.get("PYTHONPATH")]))
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        cmd = [sys.executable, "-m", "pytest", self._rel(target) or ".",
               "-q", "--tb=short", "--no-header", "-p", "no:cacheprovider"]
        try:
            proc = subprocess.run(cmd, cwd=self.repo_root, env=env, capture_output=True,
                                  text=True, encoding="utf-8", errors="replace",
                                  timeout=self.test_timeout)
        except subprocess.TimeoutExpired:
            self.last_test_run = TestRun(-1, "timeout")
            raise ToolError(f"tests timed out after {self.test_timeout}s") from None
        output = (proc.stdout + proc.stderr).strip()
        self.last_test_run = TestRun(proc.returncode, output)
        return f"exit_code: {proc.returncode}\n{_truncate(output)}"
