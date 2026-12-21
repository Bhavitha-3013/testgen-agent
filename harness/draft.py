"""Step 1 of whole-repo mode: a one-shot draft per module, then keep only what passes.

Evaluation showed that one call with the whole module ("write a complete test file") gets
many useful tests for very few tokens, while the agent loop spends most of its budget
re-sending context. So the agent starts from that draft instead of from nothing:

  1. one call per module (the same prompt as the baseline), saved through write_test_file,
     so the quality filter drops tests that can't catch bugs
  2. the harness runs everything and deletes draft tests that fail (curator)
  3. the planner then works only on what the draft left uncovered, and the mutant round
     adds tests for the bugs the combined suite still misses
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field

from harness.baseline import PROMPT, SYSTEM, extract_code
from harness.context import import_path
from harness.curator import curate
from harness.providers.base import LLMProvider
from harness.tools import Toolbox
from harness.tracker import Tracker


@dataclass
class DraftResult:
    files: list[str] = field(default_factory=list)
    tests_written: int = 0
    tests_kept: int = 0
    errors: list[str] = field(default_factory=list)


def salvage(code: str) -> str:
    """If a reply was cut off mid-test, keep everything up to the last complete test."""
    try:
        ast.parse(code)
        return code
    except SyntaxError:
        pass
    lines = code.splitlines()
    starts = [i for i, line in enumerate(lines) if re.match(r"(def|class|async def|@)\s*\w", line)]
    for cut in reversed(starts):
        candidate = "\n".join(lines[:cut]).rstrip() + "\n"
        try:
            ast.parse(candidate)
            return candidate
        except SyntaxError:
            continue
    return code


def draft_file_for(module: str, toolbox: Toolbox) -> str:
    stem = re.sub(r"[^a-zA-Z0-9]+", "_", module.removesuffix(".py")).strip("_").removeprefix("src_")
    name, n = f"tests/test_{stem}_draft.py", 1
    while name in toolbox.existing_tests:
        n += 1
        name = f"tests/test_{stem}_draft{n}.py"
    return name


def draft_tests(provider: LLMProvider, toolbox: Toolbox, tracker: Tracker, modules: list[str],
                log=print) -> DraftResult:
    result = DraftResult()
    root = toolbox.repo_root
    for module in modules:
        if tracker.over_budget:
            log("Stopping drafts: reached the budget.")
            break
        tracker.module = module
        source = (root / module).read_text(encoding="utf-8")
        provider.start(SYSTEM, PROMPT.format(module=module, import_path=import_path(module),
                                             source=source), [])
        t0 = tracker.step_started(1, 1)
        try:
            turn = provider.next_turn()
        except Exception as exc:  # e.g. the module is too big for a free tier: the planner covers it
            message = provider.describe_error(exc)
            log(f"  draft {module}: skipped ({message.splitlines()[0][:200]})")
            result.errors.append(f"draft {module}: {message[:300]}")
            continue
        tracker.model_replied(1, turn, t0)
        path = draft_file_for(module, toolbox)
        res = toolbox.execute("draft", "write_test_file",
                              {"path": path, "content": salvage(extract_code(turn.text))})
        if res.is_error:
            log(f"  draft {module}: not usable ({res.content.splitlines()[0][:200]})")
            continue
        count = re.search(r"\((\d+) tests\)", res.content)
        result.tests_written += int(count.group(1)) if count else 0
        result.files.append(path)
        log(f"  draft {module} -> {res.content.splitlines()[0]}")

    if result.files:
        curation = curate(toolbox)  # deletes failing draft tests; files that don't import go too
        result.tests_kept = sum(1 for k in curation.kept if k.split("::")[0] in result.files)
        log(f"Draft: {result.tests_kept} of {result.tests_written} tests pass and are kept "
            f"({curation.summary()})")
    return result


def modules_to_draft(toolbox: Toolbox, modules: list[str]) -> list[str]:
    """Modules that existing tests don't fully cover yet (all of them in a repo without tests)."""
    report = toolbox.runner.run(toolbox.repo_root, ".")
    percent = {f.path: f.percent for f in report.files}
    return [m for m in modules if percent.get(m, 0.0) < 100.0]
