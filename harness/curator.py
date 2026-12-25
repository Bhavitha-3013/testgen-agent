"""Keep only tests that earn their place.

After the agent finishes, the harness (not the model) decides what stays:
  1. Run every test once, recording which test covered which lines.
  2. Delete the agent's tests that still fail. No failing tests are left behind.
  3. Optional (prune_redundant=True, `--prune-redundant`): greedily keep only passing tests that
     cover lines nothing else covers yet. Off by default: evaluation showed that tests covering
     the same lines with different inputs catch different bugs, so pruning them lowered the
     mutation score.
  4. Run everything again to confirm, and report coverage before -> after.

Tests that existed before the run are never touched.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from harness.quality import remove_tests, split_nodeid
from harness.results import TestReport
from harness.tools import Toolbox

Line = tuple[str, int]  # (source file, line number)


@dataclass
class CurationResult:
    coverage_before: float
    coverage_after: float
    kept: list[str] = field(default_factory=list)
    removed: list[tuple[str, str]] = field(default_factory=list)  # (test, reason)
    final_report: TestReport | None = None

    def summary(self) -> str:
        final = self.final_report.summary() if self.final_report else "not run"
        return (f"coverage {self.coverage_before:.0f}% -> {self.coverage_after:.0f}%; "
                f"kept {len(self.kept)} new tests, removed {len(self.removed)}; final run: {final}")

    @property
    def ok(self) -> bool:
        return bool(self.final_report and self.final_report.ok)


def _key(file: str, test: str) -> str:
    return f"{file}::{test}" if test else file


def curate(toolbox: Toolbox, protect: set[str] = frozenset(),
           prune_redundant: bool = False) -> CurationResult:
    """`protect`: files whose passing tests are always kept (e.g. tests written to catch mutants)."""
    root, runner = toolbox.repo_root, toolbox.runner
    new_files = [f for f in toolbox.files_written if (root / f).exists()]
    removed: list[tuple[str, str]] = list(toolbox.removed)

    report = runner.run(root, ".", contexts=True)

    # --- which lines each test covers -------------------------------------
    statements = sum(fc.statements for fc in report.files)
    lines_by_test: dict[str, set[Line]] = {}
    import_time: set[Line] = set()  # lines run while importing (no test context)
    for fc in report.files:
        for line, contexts in fc.contexts.items():
            for ctx in contexts:
                if not ctx:
                    import_time.add((fc.path, line))
                    continue
                file, test = split_nodeid(ctx)
                lines_by_test.setdefault(_key(file, test), set()).add((fc.path, line))

    failing: set[str] = set()
    for failure in report.failures:
        file, test = split_nodeid(failure.test)
        failing.add(_key(file, test))

    def is_new(key: str) -> bool:
        return key.split("::", 1)[0] in new_files

    # --- coverage before: only tests that existed before the run -------------
    old_tests = {k for k in lines_by_test if not is_new(k) and k not in failing}
    covered: set[Line] = set().union(*(lines_by_test[k] for k in old_tests)) if old_tests else set()
    if old_tests:
        covered |= import_time
    before = 100.0 * len(covered) / statements if statements else 0.0

    # --- 1. delete the agent's failing tests --------------------------------
    to_remove: dict[str, set[str]] = {}
    for key in sorted(failing):
        if is_new(key):
            file, _, test = key.partition("::")
            to_remove.setdefault(file, set()).add(test)
            removed.append((key, "still failing at the end"))

    # --- 2. greedy: keep tests that add coverage ----------------------------
    candidates = {k: v for k, v in lines_by_test.items() if is_new(k) and k not in failing}
    kept: list[str] = []
    for key in sorted(candidates):
        if not prune_redundant or key.split("::", 1)[0] in protect:
            kept.append(key)
            covered |= candidates[key] | import_time
    for key in kept:
        del candidates[key]
    while candidates:
        # most new lines wins; ties go to the test that comes first by name
        best = min(candidates, key=lambda k: (-len(candidates[k] - covered), k))
        gain = candidates[best] - covered
        if not gain:
            break
        kept.append(best)
        covered |= gain | import_time
        del candidates[best]
    for key in sorted(candidates):
        file, _, test = key.partition("::")
        to_remove.setdefault(file, set()).add(test)
        removed.append((key, "adds no new coverage"))

    for file, tests in to_remove.items():
        path = root / file
        if not path.exists():
            continue
        if "" in tests:            # file failed to import
            path.unlink()
        else:
            remove_tests(path, tests)  # deletes the file if no tests remain
    toolbox.files_written[:] = [f for f in toolbox.files_written if (root / f).exists()]

    # --- 3. confirm ----------------------------------------------------------
    final = runner.run(root, ".")
    after = final.coverage_percent if final and final.coverage_percent is not None else before
    return CurationResult(round(before, 1), round(after, 1), kept, removed, final)
