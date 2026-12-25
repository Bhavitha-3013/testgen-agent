"""The online page: the same agent, running inside the visitor's web browser.

Python itself runs in the browser (Pyodide), in a background worker (webui/online/worker.js).
This file replaces the three things a browser doesn't have:

  - Docker and subprocesses: BrowserRunner runs pytest in this same Python
  - the `openai` package: a small stand-in that sends requests through the browser
  - the cli.py process: run() calls cli.main() and reports progress like webjobs.Job does

There is no Docker sandbox here. The browser tab is the boundary: the tests can't reach the
visitor's files, and the page only lets the worker connect to this site and the AI services.
"""

from __future__ import annotations

import base64
import contextlib
import io
import json
import logging
import os
import shutil
import sys
import threading
import time
import types
import zipfile
from pathlib import Path

from harness.sandbox import PER_TEST_TIMEOUT, Runner
from harness.webjobs import (DEMO_DELAY, DEMO_REPO, InputError, Job, Progress, check_code,
                             check_module_name, read_sources, save_project, test_files)


# ---- running pytest --------------------------------------------------------------------------
class TimeLimit:
    """Ends a test that loops forever. pytest-timeout needs signals or threads, which a browser
    doesn't have, so Python itself reports every jump and call, and this checks the clock."""

    TOOL = 4  # sys.monitoring id; coverage uses 1

    def __init__(self, per_test: float, whole_run: float) -> None:
        self.per_test = per_test
        self.run_ends = time.monotonic() + whole_run
        self.timed_out = False
        self._start()

    def _start(self) -> None:
        self.ends = time.monotonic() + self.per_test

    def pytest_runtest_logstart(self) -> None:
        self._start()

    def pytest_collectstart(self) -> None:
        self._start()

    def check(self, *_) -> None:
        import pytest
        now = time.monotonic()
        if now > self.run_ends:
            self.timed_out = True
            self.run_ends = float("inf")  # say it once, then let pytest finish
            pytest.exit("the test run took too long")
        if now > self.ends:
            self._start()
            pytest.fail(f"Timeout (>{self.per_test:g}s)")

    def sleep(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.check()

    def __enter__(self):
        mon = sys.monitoring
        mon.use_tool_id(self.TOOL, "testpilot-time-limit")
        for event in (mon.events.JUMP, mon.events.PY_START):
            mon.register_callback(self.TOOL, event, self.check)
        mon.set_events(self.TOOL, mon.events.JUMP | mon.events.PY_START)
        self._real_sleep, time.sleep = time.sleep, self.sleep
        return self

    def __exit__(self, *_):
        time.sleep = self._real_sleep
        sys.monitoring.set_events(self.TOOL, 0)
        sys.monitoring.free_tool_id(self.TOOL)


class BrowserRunner(Runner):
    """Runs pytest in this Python, because a browser can't start another one."""

    name = "your browser, no Docker"
    has_timeout_plugin = False  # TimeLimit does it

    def _execute(self, repo_root, args, out_dir):
        import pytest
        root, output = Path(repo_root).resolve(), io.StringIO()
        saved = os.getcwd(), list(sys.path), dict(os.environ), sys.dont_write_bytecode
        os.chdir(root)
        sys.path[:0] = [str(root), str(root / "src")]
        os.environ["COVERAGE_FILE"] = str(out_dir / ".coverage")
        # Python 3.14's default (sys.monitoring) notes only the first test that runs each line, so
        # later tests would look as if they covered nothing and be left out of the count.
        os.environ["COVERAGE_CORE"] = "pytrace"
        sys.dont_write_bytecode = True
        limit = TimeLimit(PER_TEST_TIMEOUT, self.timeout)
        try:
            with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output), limit:
                code = int(pytest.main([*args, "--capture=sys"], plugins=[limit]))
        finally:
            os.chdir(saved[0])
            sys.path[:] = saved[1]
            os.environ.clear()
            os.environ.update(saved[2])
            sys.dont_write_bytecode = saved[3]
            self._forget(root)
        return code, output.getvalue(), limit.timed_out

    @staticmethod
    def _forget(root: Path) -> None:
        """Every run imports the project's files again, like a new Python would."""
        for name, module in list(sys.modules.items()):
            where = [getattr(module, "__file__", None), *(getattr(module, "__path__", None) or [])]
            if any(isinstance(w, str) and Path(w).is_relative_to(root) for w in where):
                del sys.modules[name]


# ---- calling the AI --------------------------------------------------------------------------
class APIStatusError(Exception):
    def __init__(self, status: int, body) -> None:
        super().__init__(f"Error code: {status} - {body}")
        self.status_code, self.body = status, body


class BrowserAPIConnectionError(Exception):
    """Not one of the names base.py waits minutes for: someone is watching the page."""


class Message(types.SimpleNamespace):
    def model_dump(self, exclude_none: bool = True) -> dict:
        return {k: v for k, v in self.raw.items() if v is not None or not exclude_none}


def _namespace(value):
    if isinstance(value, dict):
        return types.SimpleNamespace(**{k: _namespace(v) for k, v in value.items()})
    return [_namespace(v) for v in value] if isinstance(value, list) else value


def make_openai(post, sleep=None) -> types.ModuleType:
    """A stand-in for the `openai` package, with only what openai_provider.py uses.

    `post(json text)` sends one chat request and returns JSON: {"status", "text", "retry_after"}.
    The browser side adds the address and the key, so the key never enters Python.
    """
    log = logging.getLogger("openai")

    class OpenAI:
        def __init__(self, api_key=None, base_url=None, max_retries=2, **_) -> None:
            self.max_retries = max_retries
            self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self.create))

        def create(self, **request):
            for attempt in range(self.max_retries + 1):
                answer = json.loads(post(json.dumps(request)))
                status, text = answer["status"], answer["text"]
                last = attempt == self.max_retries
                if status == 200:
                    return self.parse(json.loads(text))
                if status == 0:
                    if attempt == min(self.max_retries, 2):
                        raise BrowserAPIConnectionError("Connection error.")
                    wait = min(2 ** attempt, 8)
                else:
                    try:
                        body = json.loads(text)
                    except ValueError:
                        body = text[:500]
                    daily = "per day" in text or "PerDay" in text
                    if last or daily or not (status in (408, 409, 429) or status >= 500):
                        raise APIStatusError(status, body)
                    wait = min(float(answer.get("retry_after") or 0) or 2 ** (attempt + 1), 60)
                log.info("Retrying request to /chat/completions in %f seconds", wait)
                (sleep or time.sleep)(wait)

        @staticmethod
        def parse(data: dict):
            response = _namespace(data)
            for choice, raw in zip(response.choices, data["choices"]):
                m = raw["message"]
                choice.message = Message(raw=m, content=m.get("content"),
                                         tool_calls=_namespace(m.get("tool_calls") or []))
                choice.finish_reason = raw.get("finish_reason")
            response.usage = _namespace(data.get("usage") or {})
            return response

    module = types.ModuleType("openai")
    module.OpenAI = OpenAI
    return module


# ---- one run ---------------------------------------------------------------------------------
# what webjobs says -> what is true online
ONLINE_WORDS = {
    "Check the key in your .env file, or make a new one.": "Check that you copied all of it, or make a new one.",
    "Follow the setup steps at the top of the page.": "Add it at the top of the page.",
    "which the sandbox doesn't have": "which the online version doesn't have",
    "TestPilot's sandbox doesn't have": "the online version doesn't have",
}


def online(text: str) -> str:
    for local, here in ONLINE_WORDS.items():
        text = text.replace(local, here)
    return text


class BrowserJob(Job):
    """Same log, progress and result as webjobs.Job, without a separate process."""

    def __init__(self, folder: Path, repo: Path) -> None:
        self.folder, self.repo = folder, repo
        self.log: list[str] = []
        self.progress = Progress()
        self._stop = False
        self._before = test_files(repo)
        self._lock = threading.Lock()

    def new_tests(self) -> list[dict]:
        return [{"file": f, "content": (self.repo / f).read_text(encoding="utf-8")}
                for f in sorted(test_files(self.repo) - self._before)]

    def collect(self) -> dict:
        result = self._collect()
        result["notes"] = [online(n) for n in result["notes"]]
        return result


class LineWriter(io.TextIOBase):
    """Hands over what cli.py prints, one complete line at a time."""

    def __init__(self, line) -> None:
        self.line, self.rest = line, ""

    def write(self, text: str) -> int:
        *lines, self.rest = (self.rest + text).split("\n")
        for line in lines:
            self.line(line)
        return len(text)


def zipped(tests: list[dict]) -> str:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        for t in tests:
            z.writestr(t["file"], t["content"])
    return base64.b64encode(buffer.getvalue()).decode()


def run(request: str, post, emit, root: str = "/work") -> None:
    """Do one run. `request` is what the page sends to web.py's /api/run, plus "provider".
    `emit(type, json)` tells the page what happens; the last one is "refused" or "done"."""
    import cli
    from harness.webjobs import PROJECT_ROOT

    def send(kind: str, **data) -> None:
        emit(kind, json.dumps(data))

    body = json.loads(request)
    folder = Path(root)
    shutil.rmtree(folder, ignore_errors=True)
    repo = folder / "project"
    provider, demo = body.get("provider", "groq"), body["mode"] == "demo"
    try:
        if demo:
            title = "shipping.py"
            shutil.copytree(DEMO_REPO, repo, ignore=shutil.ignore_patterns("tests", "__pycache__"))
        elif body["mode"] == "paste":
            code = str(body.get("code", "")).replace("\r\n", "\n")
            title = check_module_name(str(body.get("name", "")))
            check_code(code)
            save_project({title: code.encode("utf-8")}, repo)
        else:
            title = str(body.get("name") or "folder")[:100]
            save_project({str(f["path"]): base64.b64decode(f["data"]) for f in body["files"]}, repo)
    except InputError as exc:
        return send("refused", error=online(str(exc)))

    job = BrowserJob(folder, repo)
    send("started", title=title, sources=read_sources(repo))
    shown: list[dict] = []

    def line(text: str) -> None:
        nonlocal shown
        job.log.append(text)
        job.progress.feed(text)
        tests = job.new_tests()
        if tests != shown:  # kept by the page, so Stop doesn't lose them
            shown = tests
            send("tests", tests=tests, zip=zipped(tests))
        send("line", text=text, waiting_until=job.progress.waiting_until, progress=job.progress.as_dict())

    os.environ["TESTPILOT_DEMO_DELAY"] = DEMO_DELAY
    if not demo:
        sys.modules["openai"] = make_openai(post)
        os.environ[f"{provider.upper()}_API_KEY"] = "added-by-the-browser"
    args = [str(repo), "--provider", "demo" if demo else provider, "--log-dir", str(folder / "log"),
            "--no-color"]
    if not demo:
        args += ["--max-tokens", str(int(body["max_tokens"]))]
    cli.make_runner = lambda kind, timeout, warn: BrowserRunner(timeout)
    os.chdir(PROJECT_ROOT)
    writer = LineWriter(line)
    with contextlib.redirect_stdout(writer), contextlib.redirect_stderr(writer):
        try:
            cli.main(args)
        except Exception as exc:  # the page must never be left waiting
            print(f"Error: {type(exc).__name__}: {exc}")
    result = job.collect()
    send("done", result=result, zip=zipped(result["tests"]))
