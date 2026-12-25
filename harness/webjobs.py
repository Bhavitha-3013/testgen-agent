"""One run started from the local web page (web.py).

The page doesn't have its own copy of the agent: it saves the code into a new folder under
runs/web/, starts `cli.py` on it as a separate process, and turns what cli.py prints into
progress the page can show. A separate process is also what makes the Stop button simple.
"""

from __future__ import annotations

import ast
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path, PurePosixPath

from harness.planner import select_modules, source_files
from harness.sandbox import JOB_LABEL
from harness.workspace import ALWAYS_SKIP

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEMO_REPO = PROJECT_ROOT / "examples" / "shipping"
DEMO_DELAY = "2.5"  # seconds per prepared answer, so people can follow the steps

MAX_FILES = 2_000
MAX_TOTAL_BYTES = 20_000_000
MAX_LOG_LINES = 5_000
MAX_SOURCE_CHARS = 1_000_000  # how much code the page shows
SECRET_SUFFIXES = {".pem", ".key", ".pfx", ".p12"}
# names Windows treats as devices, whatever the extension
WINDOWS_RESERVED = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)),
                    *(f"lpt{i}" for i in range(1, 10))}


class InputError(Exception):
    """Something about the submitted code the person can fix. The text is shown on the page."""


# ---- input ---------------------------------------------------------------------------------
def check_module_name(name: str) -> str:
    """'Shopping Cart' problems are caught here, before any tokens are spent."""
    name = name.strip() or "my_code.py"
    if not name.endswith(".py"):
        name += ".py"
    stem = name[:-3]
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", stem) or stem.lower() in WINDOWS_RESERVED:
        raise InputError("The file name can only use letters, numbers and _ , and can't start with "
                         "a number. For example: shopping_cart.py")
    if stem.startswith("test_") or stem.endswith("_test") or stem in {"conftest", "setup"}:
        raise InputError(f"{name} looks like a test or setup file, so TestPilot would skip it. "
                         "Use another name, like my_code.py")
    if stem in sys.stdlib_module_names or stem in {"pytest", "tests", "coverage"}:
        raise InputError(f"Python already has a module called {stem}, so tests would import the "
                         f"wrong one. Use another name, like my_{stem}.py")
    return name


def check_code(code: str) -> None:
    if not code.strip():
        raise InputError("Paste some Python code first.")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise InputError(f"Python can't read this code: {exc.msg} (line {exc.lineno}).") from None
    except ValueError as exc:
        raise InputError(f"Python can't read this code: {exc}.") from None
    if not any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) for n in ast.walk(tree)):
        raise InputError("There is no function in this code. TestPilot tests functions and "
                         "methods, so put the code inside a function (def ...) first.")


def clean_path(raw: str) -> str | None:
    """A safe repo-relative path, or None for a file that should be left out (.env, .venv, ...)."""
    path = PurePosixPath(raw.replace("\\", "/"))
    parts = path.parts

    def unusable(p: str) -> bool:
        return (p == ".." or bool(re.search(r'[<>:"|?*\x00-\x1f]', p)) or p.endswith((".", " "))
                or p.split(".")[0].lower() in WINDOWS_RESERVED)

    if not parts or path.is_absolute() or any(map(unusable, parts)):
        raise InputError(f"This file has a name TestPilot can't use: {raw[:200]}")
    if any(p.startswith(".") or p in ALWAYS_SKIP or p.endswith(".egg-info") for p in parts) \
            or path.suffix.lower() in SECRET_SUFFIXES:
        return None
    return path.as_posix()


def save_project(files: dict[str, bytes], dest: Path) -> None:
    """Write the submitted files into `dest` and check there is something to test."""
    kept = {p: data for raw, data in files.items() if (p := clean_path(raw))}
    if not any(p.endswith(".py") for p in kept):
        raise InputError("There are no Python (.py) files in this folder.")
    if len(kept) > MAX_FILES or sum(map(len, kept.values())) > MAX_TOTAL_BYTES:
        raise InputError(f"This folder is too big (the limit is {MAX_FILES:,} files or "
                         f"{MAX_TOTAL_BYTES // 1_000_000} MB). Choose the folder that holds just your code.")
    for rel, data in kept.items():
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    modules = source_files(dest)
    if not modules:
        raise InputError("This folder only has tests, docs or setup files, so there is no code to test.")
    skipped, _ = select_modules(dest)
    if len(skipped) == len(modules):
        needs = ", ".join(sorted({d for deps in skipped.values() for d in deps}))
        raise InputError(f"This code needs {needs}, which TestPilot's sandbox doesn't have. For now "
                         "it can only test code that uses Python's built-in modules.")


# ---- progress ------------------------------------------------------------------------------
# Stages, as the page names them: "draft", then "gaps", then "clean".
# (pattern in cli.py's or an API's error text, what to tell the person)
KNOWN_ERRORS = [
    (r"daily limit for \w+ model", "The free daily limit is used up. Try again tomorrow."),
    (r"\b401\b|invalid_api_key|Invalid API Key|API key not valid|valid API key",
     "The API key was refused. Check the key in your .env file, or make a new one."),
    (r"Docker is not running|docker API|docker daemon|docker run failed|dockerDesktopLinuxEngine",
     "Docker stopped responding. Open Docker Desktop, wait for \"Engine running\", then try again."),
    (r"docker build failed", "Building the Docker sandbox failed. Check your internet connection, "
                             "then run: python cli.py --check-docker"),
    (r"APIConnectionError|APITimeoutError",
     "The AI service couldn't be reached. Check your internet connection."),
    (r"\b429\b|RateLimitError", "The AI service kept saying it was busy. Wait a few minutes and try again."),
    (r"\b413\b", "Some of this code was too big for one free request, so parts were left out."),
    (r"No API key for", "There is no API key yet. Follow the setup steps at the top of the page."),
]


class Progress:
    """Reads cli.py's output line by line and keeps a short, plain description of what's happening."""

    def __init__(self) -> None:
        self.stage = "draft"
        self.doing = "Getting ready"
        self.events: list[dict] = []  # {"stage", "text"}: one line for each thing that happened
        self.current: dict | None = None  # the functions being tested now, to highlight them
        self.waiting_until: float | None = None
        self.functions_total = 0
        self.functions_started = 0
        self.tokens = 0
        self.notes: list[str] = []

    def note(self, text: str) -> None:
        if text not in self.notes:
            self.notes.append(text)

    def feed(self, line: str) -> None:
        before = self.doing
        self._feed(line)
        if self.doing != before:
            self.events.append({"stage": self.stage, "text": self.doing})

    def _feed(self, line: str) -> None:
        text = line.strip()
        if m := re.search(r"\.\.\. .*waiting (\d+)s|Retrying request .* in ([\d.]+) seconds", text):
            self.waiting_until = time.time() + float(m.group(1) or m.group(2))
            return
        if text:
            self.waiting_until = None
        if m := re.match(r"llm: (\d+) in / (\d+) out", text):
            self.tokens += int(m.group(1)) + int(m.group(2))
        elif text.startswith("Building sandbox image"):
            self.doing = "Building the Docker sandbox (first run only, takes a few minutes)"
        elif text.startswith("Drafting a one-shot"):
            self.doing = "Requesting the initial suite from the model"
        elif m := re.match(r"draft (\S+) -> Wrote \S+ \((\d+) tests\)", text):
            self.doing = f"Got {m.group(2)} draft tests for {m.group(1)}"
        elif m := re.match(r"Draft: (\d+) of (\d+) tests pass", text):
            self.doing = f"Suite executed: {m.group(1)} of {m.group(2)} tests kept"
        elif text.startswith("Baseline:"):
            self.stage, self.doing = "gaps", "Scanning for uncovered lines"
        elif m := re.match(r"Found (\d+) functions with untested", text):
            self.functions_total = int(m.group(1))
        elif m := re.match(r"=== (\S+) \(\d+/\d+\): (.+)", text):
            self.functions_started += len(m.group(2).split(", "))
            self.current = {"file": m.group(1), "functions": m.group(2).split(", ")}
            self.doing = f"Writing tests for {m.group(2)} in {m.group(1)}"
        elif text.startswith("→ run_tests"):
            self.doing = "Running the new tests"
        elif text.startswith("✓ Result:"):
            self.doing = "Reading the test results: " + text.removeprefix("✓ Result:").split("(exit_code")[0].strip()
        elif text.startswith("Checking which tests to keep"):
            self.current = None
            self.stage, self.doing = "clean", "Re-running the full suite and pruning failing tests"
        elif re.match(r"Stopping( drafts)?: reached the budget|Run budget:", text):
            self.note("The token budget was used up, so some code may still be untested. "
                      "Choose a larger budget to go further.")
        elif m := re.match(r"Skipping (\S+): needs (.+?) \(", text):
            self.note(f"{m.group(1)} was skipped because it needs {m.group(2)}, which the sandbox doesn't have.")
        elif re.match(r"Error:|Run error:|draft \S+: skipped|Curation failed|Final check failed", text) \
                or re.match(r"[\w.]*(Error|Exception|DailyLimitReached|ContextTooSmall): ", text):
            for pattern, message in KNOWN_ERRORS:
                if re.search(pattern, text):
                    if "try again" in message and any("daily limit" in n for n in self.notes):
                        break  # the same error's second line: a few minutes won't help
                    self.note(message)
                    break

    def as_dict(self) -> dict:
        return {
            "stage": self.stage, "doing": self.doing, "events": self.events[-60:],
            "current": self.current, "tokens": self.tokens,
            "waiting_seconds": max(0, round(self.waiting_until - time.time())) if self.waiting_until else 0,
            "functions_total": self.functions_total,
            "functions_started": min(self.functions_started, self.functions_total),
        }


# ---- the run -------------------------------------------------------------------------------
def test_files(root: Path) -> set[str]:
    return {p.relative_to(root).as_posix() for p in (root / "tests").rglob("test_*.py")}


def read_sources(root: Path) -> list[dict]:
    """The code under test, to show next to the run."""
    out, size = [], 0
    for rel in source_files(root):
        text = (root / rel).read_text(encoding="utf-8", errors="replace")
        size += len(text)
        if size > MAX_SOURCE_CHARS:
            break
        out.append({"file": rel, "content": text})
    return out


test_files.__test__ = False  # not a pytest test


class Job:
    """One cli.py process, its live log and its result."""

    def __init__(self, folder: Path, repo: Path, cli_args: list[str], title: str, demo: bool = False,
                 cli: list[str] | None = None) -> None:
        self.id = uuid.uuid4().hex[:12]
        self.folder, self.repo, self.title, self.demo = folder, repo, title, demo
        self.state = "running"  # running | done | empty | stopped
        self.result: dict | None = None
        self.log: list[str] = []
        self.progress = Progress()
        self.started = time.time()
        self.finished: float | None = None
        self._stop = False
        self._before = test_files(repo)
        self.sources = read_sources(repo)
        self._lock = threading.Lock()
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", TESTPILOT_JOB=self.id,
                   TESTPILOT_DEMO_DELAY=DEMO_DELAY)
        cmd = [*(cli or [sys.executable, str(PROJECT_ROOT / "cli.py")]), str(repo), *cli_args,
               "--log-dir", str(folder / "log"), "--no-color"]
        group = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt"
                 else {"start_new_session": True})
        self.process = subprocess.Popen(cmd, cwd=PROJECT_ROOT, env=env, stdin=subprocess.DEVNULL,
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                        encoding="utf-8", errors="replace", **group)
        self.thread = threading.Thread(target=self._follow, daemon=True)
        self.thread.start()

    def _follow(self) -> None:
        for line in self.process.stdout:
            line = line.rstrip("\n")
            with self._lock:
                if len(self.log) < MAX_LOG_LINES:
                    self.log.append(line)
                self.progress.feed(line)
        self.process.wait()
        try:
            result = self._collect()
        except Exception as exc:  # the page must never be left waiting for a finished run
            result = {"tests": [], "notes": [f"The results couldn't be read: {type(exc).__name__}: {exc}"]}
        with self._lock:
            self.result = result
            self.finished = time.time()
            self.state = "stopped" if self._stop else "done" if result["tests"] else "empty"

    def _collect(self) -> dict:
        tests = [{"file": f, "content": (self.repo / f).read_text(encoding="utf-8")}
                 for f in sorted(test_files(self.repo) - self._before)]
        logs = sorted((self.folder / "log").glob("run_*.json"))
        meta = json.loads(logs[-1].read_text(encoding="utf-8"))["meta"] if logs else {}
        curation = meta.get("curation") or {}
        draft_removed = (meta.get("draft") or {}).get("removed", [])
        notes = list(self.progress.notes)
        if not tests and not notes and not self._stop:
            if any("Nothing to do" in line for line in self.log):
                notes.append("The tests in this folder already run every line, so there was nothing to add.")
            else:
                notes.append("The AI didn't produce any test that passed. Trying again often helps. "
                             "The details below show what happened.")
        return {
            "tests": tests, "notes": notes,
            "checked": bool(curation),  # False after Stop: nobody ran the final clean-up
            "kept": len(curation.get("kept", [])),
            "removed": [{"test": t, "why": why} for t, why in
                        [*draft_removed, *curation.get("removed", []),
                          *curation.get("rejected_at_write", [])]],
            "coverage_before": curation.get("coverage_before"),
            "coverage_after": curation.get("coverage_after"),
            "final": curation.get("final"),
            "coverage": meta.get("coverage", {}),  # file -> percent, missing and executed lines
            "had_tests": bool(self._before),  # then "final" counts those tests too
            "folder": str(self.repo / "tests"),
        }

    def stop(self) -> None:
        """End cli.py and any container it started."""
        if self.process.poll() is not None:
            return
        self._stop = True
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(self.process.pid), "/T", "/F"], capture_output=True)
        else:
            os.killpg(self.process.pid, signal.SIGKILL)
        try:
            ids = subprocess.run(["docker", "ps", "-q", "--filter", f"label={JOB_LABEL}={self.id}"],
                                 capture_output=True, text=True, timeout=20).stdout.split()
            if ids:
                subprocess.run(["docker", "kill", *ids], capture_output=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            pass  # no Docker: nothing to clean up

    def snapshot(self, since: int = 0) -> dict:
        with self._lock:
            return {"id": self.id, "title": self.title, "demo": self.demo, "state": self.state,
                    "seconds": round((self.finished or time.time()) - self.started),
                    "progress": self.progress.as_dict(), "result": self.result,
                    "log": self.log[since:], "log_total": len(self.log)}
