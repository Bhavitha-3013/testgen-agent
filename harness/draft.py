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

from harness.baseline import PART_NOTE, PROMPT, SYSTEM, extract_code, is_too_large, split_source
from harness.context import import_path
from harness.curator import curate
from harness.providers.base import FatalProviderError, LLMProvider
from harness.tools import Toolbox
from harness.tracker import Tracker


# The draft is part of TestPilot, so it may ask for more than the plain baseline prompt does.
DRAFT_EXTRA = """
Write several tests per function: one for each branch and boundary, each asserting the exact
expected value (or the exception type and message).{only}
"""
FUNCTIONS_PER_PART = 5  # for providers with small requests: draft a few functions per call


def function_groups(source: str, size: int) -> list[list[str]]:
    """Top-level functions and classes, in groups of `size` (one group = one draft call)."""
    names = [n.name for n in ast.parse(source).body
             if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
             and not n.name.startswith("_")]
    return [names[i:i + size] for i in range(0, len(names), size)] or [[]]


@dataclass
class DraftResult:
    files: list[str] = field(default_factory=list)
    tests_written: int = 0
    tests_kept: int = 0
    errors: list[str] = field(default_factory=list)
    removed: list[tuple[str, str]] = field(default_factory=list)  # (test, reason)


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


def draft_file_for(module: str, toolbox: Toolbox, part: int = 1) -> str:
    stem = re.sub(r"[^a-zA-Z0-9]+", "_", module.removesuffix(".py")).strip("_").removeprefix("src_")
    suffix = "" if part == 1 else str(part)
    name, n = f"tests/test_{stem}_draft{suffix}.py", part
    while name in toolbox.existing_tests:
        n += 1
        name = f"tests/test_{stem}_draft{n}.py"
    return name


def draft_tests(provider: LLMProvider, toolbox: Toolbox, tracker: Tracker, modules: list[str],
                log=print) -> DraftResult:
    result = DraftResult()
    root = toolbox.repo_root
    for module in modules:
        source = (root / module).read_text(encoding="utf-8")
        # Small-request providers (Groq's free tier) can't fit a whole module's tests in one
        # reply, so each call drafts tests for a few functions only.
        groups = function_groups(source, FUNCTIONS_PER_PART) if provider.max_context_chars else [[]]
        prompts = []
        for names in groups:
            only = (f"\nOnly write tests for: {', '.join(names)} (other parts are tested elsewhere)."
                    if len(groups) > 1 else "")
            prompts.append(PROMPT.format(module=module, import_path=import_path(module), source=source)
                           + DRAFT_EXTRA.format(only=only))
        part, split = 0, False
        while prompts:
            if tracker.over_budget:
                log("Stopping drafts: reached the budget.")
                break
            part += 1
            status = _draft_one(provider, toolbox, tracker, result, module, part, prompts.pop(0), log)
            if status == "too_large" and split:
                log(f"  draft {module}: a part is still too big for one request; skipped")
                result.errors.append(f"draft {module}: part {part} too big for one request")
            elif status == "too_large":
                split = True
                # the whole file doesn't fit one request: send it in parts instead
                pieces = split_source(source)
                log(f"  draft {module}: too big for one request, sending it in {len(pieces)} parts")
                prompts = [PROMPT.format(module=module, import_path=import_path(module), source=piece)
                           + PART_NOTE.format(part=i, parts=len(pieces)) + DRAFT_EXTRA.format(only="")
                           for i, piece in enumerate(pieces, 1)]
                if len(pieces) == 1:
                    break

    if result.files:
        curation = curate(toolbox)  # deletes failing draft tests; files that don't import go too
        result.removed = list(curation.removed)
        result.tests_kept = sum(1 for k in curation.kept if k.split("::")[0] in result.files)
        log(f"Draft: {result.tests_kept} of {result.tests_written} tests pass and are kept "
            f"({curation.summary()})")
        final = curation.final_report
        if final is not None and final.failures:  # should be none left: show why, to debug
            for f in final.failures[:3]:
                first = (f.message.strip().splitlines() or [""])[-1][:160]
                log(f"  still failing after clean-up: {f.test} ({f.outcome}): {first}")
    return result


def _draft_one(provider: LLMProvider, toolbox: Toolbox, tracker: Tracker, result: DraftResult,
               module: str, part: int, prompt: str, log) -> str:
    tracker.module = module
    provider.start(SYSTEM, prompt, [])
    t0 = tracker.step_started(1, 1)
    try:
        turn = provider.next_turn()
    except FatalProviderError:
        raise
    except Exception as exc:  # one failed call: the planner covers what's missing
        if is_too_large(exc):
            return "too_large"
        message = provider.describe_error(exc)
        log(f"  draft {module}: skipped ({message.splitlines()[0][:200]})")
        result.errors.append(f"draft {module}: {message[:300]}")
        return "error"
    tracker.model_replied(1, turn, t0)
    path = draft_file_for(module, toolbox, part)
    res = toolbox.execute("draft", "write_test_file",
                          {"path": path, "content": salvage(extract_code(turn.text))})
    if res.is_error:
        log(f"  draft {module}: not usable ({res.content.splitlines()[0][:200]})")
        return "error"
    count = re.search(r"\((\d+) tests\)", res.content)
    result.tests_written += int(count.group(1)) if count else 0
    result.files.append(path)
    log(f"  draft {module} -> {res.content.splitlines()[0]}")
    return "ok"


def modules_to_draft(toolbox: Toolbox, modules: list[str]) -> list[str]:
    """Modules that existing tests don't fully cover yet (all of them in a repo without tests)."""
    report = toolbox.runner.run(toolbox.repo_root, ".")
    percent = {f.path: f.percent for f in report.files}
    return [m for m in modules if percent.get(m, 0.0) < 100.0]
