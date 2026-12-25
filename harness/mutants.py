"""Mutation-guided repair: show the agent bugs its tests miss, and let it add tests for them.

After the normal run, mutmut makes small changes to each module (`<` to `<=`, `+ 1` to `+ 2`,
`return x` to `return None`, ...). A change no test notices ("survived") means the tests run that
code without really checking it. For each module we show the agent a few of those changes as
diffs and ask for tests that pass on the real code and fail on the changed code. The new tests are
protected from the coverage-based cleanup, since they add checks, not lines.

Honesty note for evaluation: mutmut's mutants are deterministic, so when the eval later measures
mutation score with mutmut, some of the measured mutants are ones the agent was shown.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from harness.agent_loop import run_agent
from harness.planner import _test_file_for
from harness.providers.base import LLMProvider
from harness.sandbox import SandboxError, mutation_on_passing_tests
from harness.tools import Toolbox
from harness.tracker import Tracker

SHOW_PER_MODULE = 8
STEPS_PER_MODULE = 10

TASK = """\
The existing tests for `{module}` do NOT notice the small code changes below. Each diff shows a
changed version of the code ("-" = real code, "+" = changed code). A good test passes on the real
code and FAILS on the changed code.

Write NEW tests that catch as many of these changes as you can, in the NEW file `{test_file}`
with write_test_file, then run it with run_tests. For each change, think about which input makes
the real and the changed code behave differently, then assert the exact result for that input
(exact return values, the exception type AND its message, boundary values like 0, 1, -1, empty).
Don't test that the changed code is wrong; test that the real code is right.
Import the code as `{import_path}`. The code of the changed functions is below, so you
don't need to read files: write the test file first.

{diffs}

{code}
"""


@dataclass
class MutantRound:
    modules: dict[str, dict] = field(default_factory=dict)  # module -> {"score", "shown", ...}
    protected_files: list[str] = field(default_factory=list)


def _changed_outside_strings(diff: str) -> bool:
    """False for mutants that only change a string literal (e.g. an error message to 'XX...XX')."""
    strip = lambda line: re.sub(r"(\"[^\"]*\"|'[^']*')", '""', line[1:]).strip()  # noqa: E731
    minus = [strip(l) for l in diff.splitlines() if l.startswith("-") and not l.startswith("---")]
    plus = [strip(l) for l in diff.splitlines() if l.startswith("+") and not l.startswith("+++")]
    return minus != plus


def mutant_function(name: str) -> str:
    """mutmut 3 name -> qualname: 'pkg.mod.x_slugify__mutmut_3' -> 'slugify',
    'pkg.xǁTableǁinsert__mutmut_1' -> 'Table.insert'."""
    last = name.split("__mutmut_")[0].rsplit(".", 1)[-1]
    if last.startswith("xǁ"):
        return ".".join(p for p in last[2:].split("ǁ") if p)
    return last[2:] if last.startswith("x_") else last


def functions_code(repo_root, module: str, names: list[str], max_chars: int) -> str:
    """Source of the mutated functions, with line numbers, so the model needn't read files."""
    import ast

    from harness.context import _functions, _segment, _start
    source = (repo_root / module).read_text(encoding="utf-8")
    lines = source.splitlines()
    nodes = {q: n for q, n, _ in _functions(ast.parse(source))}
    parts: list[str] = []
    for name in dict.fromkeys(names):
        node = nodes.get(name)
        if node is None:
            continue
        part = f"Function `{name}`:\n{_segment(lines, _start(node), node.end_lineno)}"
        if sum(len(p) for p in parts) + len(part) > max_chars:
            break
        parts.append(part)
    return "\n\n".join(parts)


def pick_mutants(survivors: list[dict], limit: int = SHOW_PER_MODULE) -> list[dict]:
    """A varied selection: survived before untested, logic changes before string changes,
    and spread over as many functions as possible."""
    def function(m: dict) -> str:
        return m["name"].split("__mutmut_")[0]

    ranked = sorted(survivors, key=lambda m: (m["status"] != "survived",
                                              not _changed_outside_strings(m["diff"])))
    picked, used = [], set()
    for round_ in range(2):  # first one per function, then fill up
        for m in ranked:
            if len(picked) >= limit:
                return picked
            if m in picked or (round_ == 0 and function(m) in used):
                continue
            picked.append(m)
            used.add(function(m))
    return picked


def kill_mutants(provider: LLMProvider, toolbox: Toolbox, tracker: Tracker, modules: list[str],
                 show: int = SHOW_PER_MODULE, steps: int = STEPS_PER_MODULE, log=print) -> MutantRound:
    from harness.context import import_path

    result = MutantRound()
    for module in modules:
        if tracker.over_budget:
            log("Stopping mutant round: reached the cost limit.")
            break
        log(f"\n=== mutants: {module} (running mutmut, can take a few minutes)")
        try:
            stats = mutation_on_passing_tests(toolbox.runner, toolbox.repo_root, [module],
                                              survivors=show * 5, log=log)
        except SandboxError as exc:
            log(f"  skipped: {str(exc).splitlines()[0]}")
            continue
        chosen = pick_mutants(stats.get("survivors", []), show)
        result.modules[module] = {"score_before": stats["score"], "shown": len(chosen)}
        log(f"  mutation score {stats['score']}%; showing the agent {len(chosen)} uncaught changes")
        if not chosen:
            continue
        test_file = _test_file_for(module, 1, toolbox).replace(".py", "_mutants.py")
        diffs = "\n\n".join(f"Change {i}:\n```diff\n{m['diff']}\n```" for i, m in enumerate(chosen, 1))
        while provider.max_context_chars and len(diffs) > provider.max_context_chars and len(chosen) > 1:
            chosen = chosen[:-1]  # small free tiers: fewer changes per request
            diffs = "\n\n".join(f"Change {i}:\n```diff\n{m['diff']}\n```"
                                  for i, m in enumerate(chosen, 1))
            result.modules[module]["shown"] = len(chosen)
        code = functions_code(toolbox.repo_root, module,
                              [mutant_function(m["name"]) for m in chosen],
                              provider.max_context_chars or 12_000)
        tracker.module = module
        toolbox.focus = {module}
        toolbox.default_test_file = test_file
        toolbox.read_limit = 0  # everything is in the prompt: write first, read later if needed
        before = set(toolbox.files_written)
        try:
            res = run_agent(provider, toolbox, TASK.format(module=module, test_file=test_file,
                                                            import_path=import_path(module),
                                                            diffs=diffs, code=code),
                            steps, tracker)
        finally:
            toolbox.read_limit = None
        info = result.modules[module]
        info["status"] = res.status
        if res.error:
            info["error"] = res.error[:500]
        # the model may pick its own file name: every file written in this round counts
        new_files = [f for f in toolbox.files_written
                     if f not in before and (toolbox.repo_root / f).exists()]
        written = bool(new_files)
        result.protected_files += new_files
        info["file_written"] = written
        log(f"  mutant round {module}: {res.status}"
            + ("" if written else " (no test file written)") + (f"; {res.error[:200]}" if res.error else ""))
    toolbox.focus = None
    return result
