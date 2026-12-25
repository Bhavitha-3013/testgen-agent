"""TestPilot command line.

    python cli.py examples/practice_repo --provider gemini                 # whole repo
    python cli.py examples/practice_repo --target calculator.py:divide     # one function
    python cli.py path/to/repo --from-scratch --max-cost 0.05              # real repo, ignore its tests
    python cli.py examples/practice_repo --provider scripted               # offline demo, no API key
    python cli.py --check-docker                                           # is the sandbox ready?
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from harness.agent_loop import DEFAULT_MAX_STEPS, build_task, run_agent
from harness.curator import curate
from harness.mutants import kill_mutants
from harness.env import MissingKeyError, load_env_file, require_key
from harness.draft import draft_tests, modules_to_draft
from harness.planner import (DEFAULT_BATCH_SIZE, DEFAULT_STEPS_PER_BATCH, run_planned,
                             select_modules, source_files)
from harness.pricing import fmt_money
from harness.providers import FREE_PROVIDERS, PROVIDERS, make_provider
from harness.providers.base import FatalProviderError
from harness.sandbox import DEFAULT_TIMEOUT, DockerRunner, SandboxError, make_runner
from harness.tools import Toolbox
from harness.tracker import Tracker
from harness.workspace import make_workspace


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="testgen", description="Generate unit tests with an LLM agent.")
    p.add_argument("repo", nargs="?", help="path to the Python repository to test")
    p.add_argument("--target", help="test only this file or file:function, e.g. calculator.py:divide")
    p.add_argument("--provider", choices=PROVIDERS, default="anthropic")
    p.add_argument("--model", help="model id (defaults depend on the provider)")
    p.add_argument("--max-steps", type=int, default=None,
                   help=f"steps per conversation (default {DEFAULT_MAX_STEPS} with --target, "
                        f"{DEFAULT_STEPS_PER_BATCH} per module batch otherwise)")
    p.add_argument("--batch-size", type=int, default=None,
                   help=f"functions per conversation in whole-repo mode (default {DEFAULT_BATCH_SIZE}, "
                        "2 for groq)")
    p.add_argument("--max-cost", type=float, default=None,
                   help="stop when the LLM cost reaches this many US dollars, e.g. 0.50")
    p.add_argument("--max-tokens", type=int, default=None,
                   help="stop after this many tokens (in + out); use it with free providers "
                        "(groq, ollama), where cost is always $0. Groq's free tier allows "
                        "200,000 tokens a day")
    p.add_argument("--from-scratch", action="store_true",
                   help="work on a copy of the repo with its existing tests removed")
    p.add_argument("--sandbox", choices=("auto", "docker", "local"), default="auto",
                   help="where tests run: docker, local (no isolation), or auto (docker if running)")
    p.add_argument("--test-timeout", type=int, default=DEFAULT_TIMEOUT,
                   help="seconds before a test run is killed")
    p.add_argument("--no-curate", action="store_true",
                   help="keep every test the agent wrote (skip the keep/delete step)")
    p.add_argument("--prune-redundant", action="store_true",
                   help="also delete passing tests that add no new line coverage")
    p.add_argument("--no-draft", action="store_true",
                   help="whole-repo mode: don't start with a one-shot test file per module "
                        "(by default each module not fully covered gets one, and the agent then "
                        "fills what it misses)")
    p.add_argument("--kill-mutants", action="store_true",
                   help="after writing tests, show the agent code changes its tests miss (mutmut, "
                        "needs Docker) so it adds stronger tests; costs extra time and tokens")
    p.add_argument("--check-docker", action="store_true",
                   help="check Docker and build the sandbox image, then exit")
    p.add_argument("--log-dir", default="runs", help="where to save the JSON run log")
    p.add_argument("--quiet", action="store_true", help="only print the final result")
    p.add_argument("--no-color", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    # Windows consoles may not be UTF-8: never crash on a character we print.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    if args.check_docker:
        return check_docker()
    if not args.repo:
        parser.error("the repo path is required")

    env_file = load_env_file()
    try:
        require_key(args.provider, env_file)
    except MissingKeyError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    repo = Path(args.repo)
    if not repo.is_dir():
        print(f"Error: repo folder not found: {args.repo}", file=sys.stderr)
        return 2
    if args.from_scratch:
        repo = make_workspace(repo, Path(args.log_dir) / "workspaces")
        print(f"Working on a copy without the repo's tests: {repo}")

    try:
        runner = make_runner(args.sandbox, args.test_timeout,
                             warn=lambda msg: print(msg, file=sys.stderr))
        if isinstance(runner, DockerRunner):
            runner.ensure_image()
    except (SandboxError, FatalProviderError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    toolbox = Toolbox(repo, runner=runner)
    protect: set[str] = set()
    provider = make_provider(args.provider, args.model)
    if provider.max_read_chars:
        toolbox.max_read_chars = provider.max_read_chars
    tracker = Tracker(verbose=not args.quiet, color=not args.no_color and sys.stdout.isatty(),
                      model=provider.model, max_cost_usd=args.max_cost,
                      max_tokens=args.max_tokens, free=args.provider in FREE_PROVIDERS)
    tracker.meta.update(repo=str(repo), provider=provider.name, model=provider.model,
                        sandbox=runner.name, target=args.target, from_scratch=args.from_scratch)

    try:
        if args.target:
            result = run_agent(provider, toolbox, build_task(args.target),
                               args.max_steps or DEFAULT_MAX_STEPS, tracker)
            if result.final_message:
                print(f"\nAgent summary:\n{result.final_message}")
            agent_ok = result.success
        else:
            if args.kill_mutants:  # keep 30% of the budget for the mutant round
                tracker.set_budget(args.max_cost, args.max_tokens, share=0.7)
            if not args.no_draft:
                skipped, _ = select_modules(repo)
                modules = modules_to_draft(toolbox, [m for m in source_files(repo) if m not in skipped])
                print(f"Drafting a one-shot test file for {len(modules)} module(s)...")
                draft = draft_tests(provider, toolbox, tracker, modules)
                tracker.meta["draft"] = {"files": draft.files, "tests_written": draft.tests_written,
                                         "tests_kept": draft.tests_kept, "removed": draft.removed}
            plan = run_planned(provider, toolbox, tracker,
                               steps_per_batch=args.max_steps or DEFAULT_STEPS_PER_BATCH,
                               batch_size=args.batch_size or provider.batch_size or DEFAULT_BATCH_SIZE,
                               log=print)
            tracker.meta["plan"] = {
                "baseline": plan.baseline.summary(),
                "skipped_modules": plan.skipped,
                "targets": [t.label for p in plan.plans for t in p.targets],
                "stopped_for_budget": plan.stopped_for_budget,
            }
            tracker.set_budget(args.max_cost, args.max_tokens)
            result = plan.runs[-1][1] if plan.runs else None
            agent_ok = bool(toolbox.files_written)
            if args.kill_mutants and toolbox.files_written:
                protect = mutant_round(provider, toolbox, tracker, runner,
                                       [p.module for p in plan.plans])
    except SandboxError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    code = finish(args, toolbox, runner, tracker, agent_ok, protect)
    log_path = tracker.save(Path(args.log_dir), result or _empty_result())
    print(f"\nRun log: {log_path}")
    return code


def mutant_round(provider, toolbox: Toolbox, tracker: Tracker, runner, modules: list[str]) -> set[str]:
    """Clean up first (so mutmut sees a passing suite), then add tests for uncaught mutants."""
    if not isinstance(runner, DockerRunner):
        print("\nSkipping --kill-mutants: mutation testing needs the Docker sandbox.")
        return set()
    print("\nCleaning up before the mutant round...")
    curate(toolbox)
    round_ = kill_mutants(provider, toolbox, tracker, modules)
    tracker.meta["mutant_round"] = round_.modules
    return set(round_.protected_files)


def finish(args, toolbox: Toolbox, runner, tracker: Tracker, agent_ok: bool,
           protect: set[str] = frozenset()) -> int:
    curation = None
    if not args.no_curate and toolbox.files_written:
        print("\nChecking which tests to keep (must pass AND add coverage)...")
        try:
            curation = curate(toolbox, protect, prune_redundant=args.prune_redundant)
        except SandboxError as exc:
            print(f"Curation failed: {exc}", file=sys.stderr)

    print("\n" + "=" * 60)
    if curation:
        tracker.meta["curation"] = {
            "coverage_before": curation.coverage_before, "coverage_after": curation.coverage_after,
            "kept": curation.kept, "removed": curation.removed,
            "rejected_at_write": toolbox.rejected_tests,
            "final": curation.final_report.summary() if curation.final_report else None,
        }
        if curation.final_report:  # the web page colours each line with this
            tracker.meta["coverage"] = {
                f.path: {"percent": f.percent, "missing": f.missing_lines, "executed": f.executed_lines}
                for f in curation.final_report.files}
        for test, reason in curation.removed:
            print(f"  removed {test}  ({reason})")
        print(f"  kept {len(curation.kept)} new tests")
        if toolbox.rejected_tests:
            print(f"  {len(toolbox.rejected_tests)} tests were refused while writing:")
            for test, why in toolbox.rejected_tests[:10]:
                print(f"    {test}: {why}")
            if len(toolbox.rejected_tests) > 10:
                print(f"    ... {len(toolbox.rejected_tests) - 10} more in the run log")
        print(f"\nCoverage: {curation.coverage_before:.0f}% -> {curation.coverage_after:.0f}%")
        print(f"Final check ({runner.name}): {curation.final_report.summary()}")
    else:
        try:
            final = runner.run(toolbox.repo_root, ".")
            print(f"Final check ({runner.name}): {final.summary()}")
        except SandboxError as exc:
            print(f"Final check failed: {exc}", file=sys.stderr)

    print(f"\nCost summary ({tracker.model}):")
    print(tracker.cost_table())
    print(f"Total: {fmt_money(tracker.total_cost_usd)}")

    if curation:
        return 0 if curation.ok and curation.kept else 1
    return 0 if agent_ok else 1


def _empty_result():
    from harness.agent_loop import AgentResult
    return AgentResult("finished", 0, "nothing to test")


def check_docker() -> int:
    """One command to see whether the Docker sandbox is ready."""
    if not DockerRunner.available():
        print("Docker is NOT ready. Install Docker Desktop, start it, wait until it says "
              "'Engine running', then try again.")
        return 1
    runner = DockerRunner()
    try:
        runner.ensure_image()
    except SandboxError as exc:
        print(f"Docker is running, but building the sandbox image failed:\n{exc}")
        return 1
    print(f"Docker is ready. Sandbox image: {runner.image}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
