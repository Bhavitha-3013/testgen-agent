"""The core agent loop.

    send prompt -> model returns tool calls -> run them -> send results back -> repeat

The loop stops when the model replies without any tool call (it is done), or
when it hits `max_steps`. One step = one model call plus the tools it asked for.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from harness.providers.base import FatalProviderError, LLMProvider
from harness.tools import Toolbox
from harness.tracker import Tracker

DEFAULT_MAX_STEPS = 15
WRITE_REMINDER_STEPS = 3  # remind the model to write its test file when this few steps are left

SYSTEM_PROMPT = """\
You are TestPilot, an agent that writes pytest unit tests for Python code.

Work like this:
1. Look at the repository with list_files and read the source you are testing.
2. Write a NEW test file with write_test_file. Tests go in tests/, named test_<module>_<thing>.py.
   Existing test files are read-only.
3. Run it with run_tests. You get pass/fail counts, the error of each failure, and coverage with
   the line numbers that are not covered yet.
   If a test fails because the test is wrong, fix the test (rewrite the whole file) and run again.
   A test that fails more than 3 times is deleted automatically, so fix it carefully or drop it.
   If a test fails because the source code has a real bug, remove that test and report the bug
   in your final summary instead. No failing tests may be left behind.
   Use the uncovered lines to add tests for branches you missed.
4. When the tests pass and you are satisfied, reply with a short summary and no tool call.
   Afterwards the harness keeps only tests that pass AND cover lines no other test covers,
   so prefer a few tests that each exercise a different branch over many near-duplicates.

Rules:
- Never try to modify source files. You can only write inside tests/.
- Import the code under test the way the repository is laid out (the repo root is on sys.path).
- Every test must check behaviour precisely enough to catch a bug:
  * assert the EXACT result (`assert f(3) == 7`), not just its type, truthiness or `is not None`;
  * test boundaries: 0, 1, -1, empty, one item, the exact value where a condition flips
    (if code says `x > 10`, test 10 and 11);
  * for errors, use `pytest.raises(ErrorType, match="part of the message")`;
  * check every part of the result that the code sets (all dict keys, list order, side effects).
  No `assert True`, no tests without assertions.
- Keep tests small, independent and deterministic.
- Tests run in a sandbox: the repository is read-only and there is no network. If code needs to
  write files, use pytest's `tmp_path` fixture.
- Never wait for real time: no time.sleep, no loops that wait for a scheduled time. Replace
  time.sleep / time.time / datetime.now with monkeypatch or unittest.mock instead. Each test is
  killed after 10 seconds.
"""


@dataclass
class AgentResult:
    status: str  # "finished" | "max_steps" | "budget" | "error"
    steps: int
    final_message: str = ""
    files_written: list[str] = field(default_factory=list)
    tests_passed: bool | None = None  # result of the last run_tests call, if any
    error: str = ""
    last_test_summary: str | None = None  # e.g. "5 passed, 2 failed, coverage 63%"

    @property
    def success(self) -> bool:
        return self.status == "finished" and bool(self.files_written) and bool(self.tests_passed)

    def summary(self) -> str:
        tests = {None: "tests never run", True: "last test run passed",
                 False: "last test run FAILED"}[self.tests_passed]
        if self.last_test_summary:
            tests += f" ({self.last_test_summary})"
        files = ", ".join(self.files_written) or "no test files written"
        extra = f" error: {self.error}" if self.error else ""
        return f"{self.steps} steps; {files}; {tests}.{extra}"


def build_task(target: str | None) -> str:
    if not target:
        return ("Write pytest unit tests for the Python source code in this repository. "
                "Cover every module, with one new test file per module, and aim for high coverage. "
                "Run the tests after writing each file.")
    if ":" in target:
        path, func = target.split(":", 1)
        return (f"Write pytest unit tests for the function `{func}` in `{path}`. "
                "Write one test file and make sure the tests run.")
    return f"Write pytest unit tests for `{target}`. Write one test file and make sure the tests run."


def run_agent(provider: LLMProvider, toolbox: Toolbox, task: str,
              max_steps: int = DEFAULT_MAX_STEPS, tracker: Tracker | None = None,
              system_prompt: str = SYSTEM_PROMPT) -> AgentResult:
    tracker = tracker or Tracker(verbose=False)
    tracker.run_started(provider=provider.name, model=provider.model,
                        repo=str(toolbox.repo_root), max_steps=max_steps)
    tracker.model = tracker.model or provider.model
    provider.start(system_prompt, task, toolbox.specs())

    def result(status: str, steps: int, message: str = "", error: str = "") -> AgentResult:
        last = toolbox.last_test_run
        return AgentResult(status, steps, message, list(toolbox.files_written),
                           None if last is None else last.ok, error,
                           None if last is None else last.summary())

    files_at_start = len(toolbox.files_written)
    toolbox.reads_since_write = 0
    for step in range(1, max_steps + 1):
        if tracker.over_budget:
            res = result("budget", step - 1, error=f"stopped: reached the budget ({tracker.budget_text()})")
            tracker.run_finished(res)
            return res
        t0 = tracker.step_started(step, max_steps)
        try:
            turn = provider.next_turn()
        except FatalProviderError:
            raise
        except Exception as exc:  # network / auth / rate-limit errors end the run cleanly
            res = result("error", step, error=provider.describe_error(exc))
            tracker.run_finished(res)
            return res
        record = tracker.model_replied(step, turn, t0)

        if not turn.tool_calls:  # the model is done
            status = "finished" if turn.stop_reason not in ("refusal", "max_tokens") else "error"
            res = result(status, step, turn.text.strip(),
                         error="" if status == "finished" else f"stop_reason={turn.stop_reason}")
            tracker.run_finished(res)
            return res

        results = []
        for call in turn.tool_calls:
            t_tool = time.monotonic()
            tool_result = toolbox.execute(call.id, call.name, call.arguments)
            tracker.tool_ran(record, call, tool_result, time.monotonic() - t_tool)
            results.append(tool_result)
        left = max_steps - step
        if results and left <= WRITE_REMINDER_STEPS and len(toolbox.files_written) == files_at_start:
            # small models can spend every step reading; a test file is the point of the run
            results[-1].content += (f"\n\nREMINDER: only {left} step(s) left and no test file "
                                    "has been written yet. Call write_test_file now.")
        provider.add_tool_results(results)

    res = result("max_steps", max_steps, error=f"stopped after {max_steps} steps")
    tracker.run_finished(res)
    return res
