"""Whole-repo mode: find untested functions, then work through them module by module.

For each module the agent gets a fresh, short conversation whose prompt holds only
the relevant code (see context.py), instead of reading whole files itself.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from harness.agent_loop import AgentResult, run_agent
from harness.context import ModulePlan, build_context, find_untested, missing_dependencies
from harness.providers.base import LLMProvider
from harness.results import TestReport
from harness.tools import Toolbox
from harness.tracker import Tracker
from harness.workspace import ALWAYS_SKIP, NON_SOURCE_DIRS, NON_SOURCE_FILES, TEST_DIRS, is_test_file

DEFAULT_BATCH_SIZE = 5        # functions per conversation
DEFAULT_STEPS_PER_BATCH = 12
READS_BEFORE_WRITE = 2  # the prompt has the code; models still tend to read file after file

TASK = """\
Write pytest unit tests for the functions below from `{module}`. They are not fully covered yet:
focus on the lines marked >>. For every `if`, comparison and arithmetic, add a test whose exact
expected value would change if that line were slightly wrong (e.g. `<` instead of `<=`).

Write them to the NEW file `{test_file}` with write_test_file, then run it with run_tests.
All the code you need is below; use read_file only if something is missing.
Import the code as shown in the module header (the repository root is on sys.path).

{context}
"""


@dataclass
class PlanResult:
    baseline: TestReport
    skipped: dict[str, list[str]]           # module -> missing third-party packages
    plans: list[ModulePlan]
    runs: list[tuple[str, AgentResult]] = field(default_factory=list)
    stopped_for_budget: bool = False


def source_files(root: Path) -> list[str]:
    files = []
    for folder, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if d not in ALWAYS_SKIP and d not in TEST_DIRS
                   and d not in NON_SOURCE_DIRS
                   and not d.startswith(".") and not d.endswith(".egg-info")]
        for n in names:
            if n.endswith(".py") and not is_test_file(n) and n not in NON_SOURCE_FILES:
                files.append(Path(folder, n).relative_to(root).as_posix())
    return sorted(files)


def select_modules(root: Path, only: list[str] | None = None) -> tuple[dict[str, list[str]], list[str]]:
    """Return (modules skipped for missing packages, modules left out because of `only`).

    Modules that need packages the sandbox doesn't have can't be tested yet, so they are
    left out of coverage too, which keeps the numbers honest.
    """
    files = source_files(root)
    skipped = {m: deps for m in files if (deps := missing_dependencies(root, m))}
    not_selected = [m for m in files if only is not None and m not in only]
    return skipped, not_selected


def _test_file_for(module: str, index: int, toolbox: Toolbox) -> str:
    stem = re.sub(r"[^a-zA-Z0-9]+", "_", module.removesuffix(".py")).strip("_")
    stem = stem.removeprefix("src_")
    name = f"tests/test_{stem}{'_' + str(index) if index > 1 else ''}.py"
    n = index
    while name in toolbox.existing_tests:
        n += 1
        name = f"tests/test_{stem}_{n}.py"
    return name


def run_planned(provider: LLMProvider, toolbox: Toolbox, tracker: Tracker,
                steps_per_batch: int = DEFAULT_STEPS_PER_BATCH,
                batch_size: int = DEFAULT_BATCH_SIZE, log=print,
                only: list[str] | None = None) -> PlanResult:
    """`only`: limit the work (and the coverage numbers) to these modules."""
    root = toolbox.repo_root
    skipped, not_selected = select_modules(root, only)
    toolbox.runner.extra_omit = sorted(set(skipped) | set(not_selected))
    for module, deps in skipped.items():
        log(f"Skipping {module}: needs {', '.join(deps)} (not installed in the sandbox)")

    baseline = toolbox.runner.run(root, ".")
    log(f"Baseline: {baseline.summary()}")
    plans = find_untested(baseline, root, set(skipped) | set(not_selected),
                          expected=source_files(root))
    total = sum(len(p.targets) for p in plans)
    log(f"Found {total} functions with untested lines in {len(plans)} modules.")
    if not plans:
        log("Nothing to do: no untested functions were found.")

    result = PlanResult(baseline, skipped, plans)
    # Round-robin over modules: every module gets its first batch before any module gets a
    # second, so a cost limit can't leave whole modules untested.
    queue = []
    for plan in plans:
        batches = [plan.targets[i:i + batch_size] for i in range(0, len(plan.targets), batch_size)]
        queue += [(index, plan.module, batch, len(batches)) for index, batch in enumerate(batches, 1)]
    queue.sort(key=lambda item: item[0])  # stable: keeps the module order within each round
    for index, module, batch, count in queue:
        if tracker.over_budget:
            result.stopped_for_budget = True
            log(f"Stopping: reached the budget ({tracker.budget_text()}).")
            toolbox.focus = None
            toolbox.read_limit = None
            return result
        tracker.module = module
        toolbox.focus = {module}
        toolbox.read_limit = READS_BEFORE_WRITE
        test_file = _test_file_for(module, index, toolbox)
        toolbox.default_test_file = test_file
        names = ", ".join(t.qualname for t in batch)
        log(f"\n=== {module} ({index}/{count}): {names}")
        task = TASK.format(module=module, test_file=test_file, context=build_context(
            root, batch, **({"max_chars": provider.max_context_chars} if provider.max_context_chars else {})))
        result.runs.append((module, run_agent(provider, toolbox, task, steps_per_batch, tracker)))
    toolbox.focus = None
    toolbox.read_limit = None
    return result
