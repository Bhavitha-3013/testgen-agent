"""Evaluate TestPilot against a one-shot baseline on real repos.

    python evals/run_eval.py --list                              # show the repos
    python evals/run_eval.py tinydb --provider gemini            # one repo: baseline + agent
    python evals/run_eval.py all --provider gemini               # every repo, one after another
    python evals/run_eval.py inflection --provider groq          # free: Groq API key, no card
    python evals/run_eval.py inflection --provider ollama        # free: model on your computer
    python evals/run_eval.py --table                             # results table from saved runs

Both methods start from scratch (the repo's own tests are removed) on the same modules:
  baseline = ask the LLM once per module, no loop, no checks
  agent    = TestPilot (planner + tools + self-repair + quality filters)
For each: coverage, number of tests, pass rate, mutation score (mutmut, in Docker),
cost and time. Results are saved in evals/results/ and summed up in RESULTS.md.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harness.baseline import run_baseline  # noqa: E402
from harness.curator import curate  # noqa: E402
from harness.mutants import kill_mutants  # noqa: E402
from harness.env import MissingKeyError, load_env_file, require_key  # noqa: E402
from harness.planner import run_planned, select_modules, source_files  # noqa: E402
from harness.pricing import usd_to_inr  # noqa: E402
from harness.draft import draft_tests  # noqa: E402
from harness.providers import FREE_PROVIDERS, PROVIDERS, make_provider  # noqa: E402
from harness.sandbox import DockerRunner, SandboxError, make_runner, mutation_on_passing_tests  # noqa: E402
from harness.tools import Toolbox  # noqa: E402
from harness.tracker import Tracker  # noqa: E402
from harness.workspace import make_workspace  # noqa: E402

EVAL_DIR = ROOT / "evals"
CLONES = EVAL_DIR / "repos"
RESULTS = EVAL_DIR / "results"
WORKSPACES = ROOT / "runs" / "eval-workspaces"
DEFAULT_MAX_COST = 0.25  # US dollars per repo per method
# Free providers cost $0, so the budget is in tokens. Baseline + agent for one repo then stays
# under Groq's free 200,000 tokens a day (the one-shot baseline uses far less than this).
FREE_TOKEN_BUDGET = 90_000
# Ollama has no daily limit, only time: give the agent room (about what $0.25 bought on Gemini
# was 600k; a laptop reads ~300k tokens in about an hour).
TOKEN_BUDGETS = {"groq": FREE_TOKEN_BUDGET, "ollama": 300_000}


def load_repos() -> list[dict]:
    return json.loads((EVAL_DIR / "repos.json").read_text(encoding="utf-8"))["repos"]


def ensure_clone(repo: dict) -> Path:
    dest = CLONES / repo["name"]
    if not dest.exists():
        print(f"Cloning {repo['url']} @ {repo['tag']} ...")
        CLONES.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--quiet", "--depth", "1", "--branch", repo["tag"],
                        repo["url"], str(dest)], check=True)
    return dest


ACCOUNT_PROBLEMS = {
    401: "the API key was refused (HTTP 401). Check the key in .env.",
    402: "the provider wants a paid plan for API use (HTTP 402). This key can't be used for free.",
    403: "this key isn't allowed to use this model (HTTP 403). Check the key or pick --model.",
}


def account_problem(errors: list[str]) -> int | None:
    """401/402/403 in the errors: retrying won't help, so the eval should stop."""
    for code in ACCOUNT_PROBLEMS:
        if any(f"Error code: {code}" in e for e in errors):
            return code
    return None


def why_no_call(errors: list[str]) -> str:
    code = account_problem(errors)
    if code:
        return ACCOUNT_PROBLEMS[code]
    if any("429" in e for e in errors):
        return "rate limit or the daily free quota (HTTP 429). Wait a while, then re-run this repo."
    return "see the error below."


def run_method(method: str, repo: dict, provider, runner, max_cost: float,
               mutation: bool, verbose: bool, kill: bool = True,
               max_tokens: int | None = None, draft: bool = True) -> dict:
    print(f"\n######## {repo['name']} / {method} ########")
    ws = make_workspace(ensure_clone(repo), WORKSPACES / method)
    skipped, not_selected = select_modules(ws, repo.get("only"))
    runner.extra_omit = sorted(set(skipped) | set(not_selected))
    modules = [m for m in source_files(ws) if m not in skipped and m not in not_selected]
    tracker = Tracker(verbose=verbose, color=False, model=provider.model, max_cost_usd=max_cost,
                      compact=True, max_tokens=max_tokens, free=provider.name in FREE_PROVIDERS)
    started = time.monotonic()

    rejected = removed = 0
    mutant_info: dict = {"modules": {}, "files": [], "tests_kept": 0}
    draft_info: dict = {}
    errors: list[str] = []
    if not modules:
        errors.append("no source modules found to test")
    try:
        if method == "baseline":
            errors += run_baseline(provider, ws, modules, tracker).errors
        else:
            toolbox = Toolbox(ws, runner=runner)
            if provider.max_read_chars:
                toolbox.max_read_chars = provider.max_read_chars
            use_kill = kill and isinstance(runner, DockerRunner)
            if use_kill:  # keep 30% of the budget for the mutant round
                tracker.set_budget(max_cost, max_tokens, share=0.7)
            if draft and modules:
                d = draft_tests(provider, toolbox, tracker, modules)
                draft_info = {"files": d.files, "tests_written": d.tests_written,
                              "tests_kept": d.tests_kept}
                errors += d.errors
            plan = run_planned(provider, toolbox, tracker, only=repo.get("only"),
                               **({"batch_size": provider.batch_size} if provider.batch_size else {}))
            tracker.set_budget(max_cost, max_tokens)
            errors += [f"{module}: {res.error[:500]}" for module, res in plan.runs
                       if res.status == "error"]
            protect: set[str] = set()
            if use_kill and toolbox.files_written:
                curate(toolbox)  # a passing suite first, so mutmut can run
                # The scored modules are held out: showing the agent the very mutants it is
                # graded on would inflate the score. The round works on the other modules.
                held_out = set(repo.get("mutate", []))
                targets = [p.module for p in plan.plans if p.module not in held_out]
                mround = kill_mutants(provider, toolbox, tracker, targets)
                protect = set(mround.protected_files)
                mutant_info = {"modules": mround.modules, "files": mround.protected_files,
                               "held_out": sorted(held_out)}
                errors += [f"mutant round {m}: {i['error']}" for m, i in mround.modules.items()
                           if i.get("error")]
            if toolbox.files_written:
                curation = curate(toolbox, protect)
                mutant_info["tests_kept"] = sum(1 for k in curation.kept
                                                if k.split("::")[0] in protect)
                removed = len(curation.removed)
            rejected = len(toolbox.rejected_tests)
    except Exception as exc:  # record it and move on to the next repo
        errors.append(f"crashed: {type(exc).__name__}: {exc}"[:800])
        print(f"  ERROR: {errors[-1]}")

    final = runner.run(ws, ".")
    seconds = time.monotonic() - started  # generation + test runs, not mutation testing

    mutation_stats = None
    if mutation and repo.get("mutate") and final.total:
        print(f"Mutation testing {', '.join(repo['mutate'])} (can take several minutes)...")
        try:
            mutation_stats = mutation_on_passing_tests(runner, ws, repo["mutate"])
            mutation_stats.pop("survivors", None)
        except SandboxError as exc:
            print(f"  mutation testing failed: {str(exc)[:300]}")
            errors.append(f"mutation testing failed: {str(exc)[:300]}")

    ran = final.passed + final.failed + final.errors
    cost = tracker.total_cost_usd
    if final.total:
        status = "ok"
    elif errors:
        status = "error"
        if not tracker.steps:
            errors.insert(0, "no LLM call succeeded: " + why_no_call(errors))
    else:
        status = "no tests"
        errors.append(f"no tests were written ({final.summary()}). pytest output: "
                      + " | ".join(final.output.strip().splitlines()[-5:])[-800:])
    result = {
        "repo": repo["name"], "tag": repo["tag"], "method": method,
        "status": status, "problems": errors[:20],
        "provider": provider.name, "model": provider.model,
        "modules": modules, "skipped_modules": skipped,
        "coverage": final.coverage_percent or 0.0,
        "tests": final.total, "passed": final.passed, "failed": final.failed, "errors": final.errors,
        "pass_rate": round(100.0 * final.passed / ran, 1) if ran else 0.0,
        "mutation": mutation_stats,
        "mutate_coverage": {f.path: f.percent for f in final.files if f.path in repo.get("mutate", [])},
        "kill_mutants": method == "agent" and kill and isinstance(runner, DockerRunner),
        "mutant_round": mutant_info,
        "draft": draft_info,
        "rejected_at_write": rejected, "removed_by_curation": removed,
        "llm_calls": len(tracker.steps), "input_tokens": tracker.input_tokens,
        "output_tokens": tracker.output_tokens,
        "cost_usd": cost, "cost_inr": None if cost is None else round(cost * usd_to_inr(), 2),
        "seconds": round(seconds, 1),
        "hit_cost_limit": tracker.over_budget,
        "workspace": str(ws),
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    target = RESULTS / f"{repo['name']}__{method}.json"
    if not tracker.steps and target.exists():
        # no LLM call worked (key, billing, quota): keep the earlier result instead of erasing it
        target = RESULTS / f"{repo['name']}__{method}.failed.txt"
        print(f"   (kept the earlier result; this failed run is in {target.name})")
    target.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"=> {method}: {status}; coverage {result['coverage']:.0f}%, {final.summary()}, "
          f"cost ${cost or 0:.4f}, {seconds:.0f}s")
    if result["mutate_coverage"]:
        print("   coverage of mutated modules: " +
              ", ".join(f"{m} {c:.0f}%" for m, c in result["mutate_coverage"].items()))
    if draft_info:
        print(f"   draft: {draft_info['tests_kept']} of {draft_info['tests_written']} one-shot tests kept")
    if method == "agent" and result["kill_mutants"]:
        if mutant_info.get("held_out"):
            print(f"   mutant round skips the scored modules: {', '.join(mutant_info['held_out'])}")
        print(f"   mutant round: {len(mutant_info['modules'])} modules checked, "
              f"{mutant_info['tests_kept']} mutant-catching tests kept")
        for m, i in mutant_info["modules"].items():
            if not i.get("file_written", True) or i.get("status") not in (None, "finished"):
                print(f"     {m}: {i.get('status')}, showed {i.get('shown')} changes, "
                      f"test file written: {i.get('file_written')}")
    for e in errors[:3]:
        print(f"   ! {e[:300]}")
    return result


# ---------------------------------------------------------------------------
# results table
# ---------------------------------------------------------------------------
def _fmt_mut(m: dict | None) -> str:
    if not m or m.get("score") is None:
        return "n/a"
    checked = m.get("checked") or (m.get("total", 0) - m.get("skipped", 0))
    return f"{m['score']:.0f}% ({m['killed']}/{checked})"


def _avg(rows: list[dict], key: str) -> float:
    return sum(r[key] for r in rows) / len(rows) if rows else 0.0


def _avg_mut(rows: list[dict]) -> str:
    scores = [r["mutation"]["score"] for r in rows if r.get("mutation") and r["mutation"].get("score") is not None]
    return f"{sum(scores) / len(scores):.0f}%" if scores else "n/a"


def rescore(repo: dict, method: str, runner) -> bool:
    """Measure the mutation score again on the tests a saved run left in its workspace.

    No LLM calls: for when only mutation testing failed (e.g. a harness fix since the run).
    """
    path = RESULTS / f"{repo['name']}__{method}.json"
    if not path.exists():
        print(f"{repo['name']} / {method}: no saved result")
        return False
    result = json.loads(path.read_text(encoding="utf-8"))
    ws = Path(result.get("workspace", ""))
    if not ws.is_dir():
        print(f"{repo['name']} / {method}: its workspace is gone ({ws}); run it again instead")
        return False
    if not repo.get("mutate"):
        print(f"{repo['name']} / {method}: this repo has no mutation testing")
        return False
    print(f"\n######## {repo['name']} / {method}: mutation testing the saved tests ########")
    problems = [p for p in result.get("problems", []) if not p.startswith("mutation testing failed")]
    try:
        stats = mutation_on_passing_tests(runner, ws, repo["mutate"])
        stats.pop("survivors", None)
        result["mutation"] = stats
        print(f"=> {method}: mutation score {stats['score']}% "
              f"({stats.get('killed', 0)}/{stats['checked']})")
    except SandboxError as exc:
        problems.append(f"mutation testing failed: {str(exc)[:300]}")
        result["mutation"] = None
        print(f"  mutation testing failed: {str(exc)[:300]}")
    result["problems"] = problems
    result["rescored"] = True
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result["mutation"] is not None


def results_table() -> str:
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(RESULTS.glob("*__*.json"))]
    if not rows:
        return "No results yet. Run: python evals/run_eval.py tinydb --provider gemini"
    rows.sort(key=lambda r: (r["repo"], r["method"] != "baseline"))
    for r in rows:  # results saved before statuses existed
        r.setdefault("status", "ok" if r.get("tests") else "no tests")
        r.setdefault("problems", [])
    lines = ["| Repo | Method | Model | Status | Mutation score (killed/checked) | Coverage | Tests | Pass rate | LLM calls | Cost (₹) | Time |",
             "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        inr = "?" if r["cost_inr"] is None else f"{r['cost_inr']:.2f}"
        cap = " (cap)" if r.get("hit_cost_limit") else ""
        lines.append(f"| {r['repo']} | {r['method']} | {r.get('model', '?')} | {r['status']} | {_fmt_mut(r['mutation'])} | {r['coverage']:.0f}% | "
                     f"{r['tests']} | {r['pass_rate']:.0f}% | {r['llm_calls']} | "
                     f"{inr}{cap} | {r['seconds']:.0f}s |")

    # Only repos where BOTH methods produced tests are compared; failed runs are listed, not
    # averaged in as zeros.
    # Both methods must also have used the same model, or the comparison says nothing.
    ok = {(r["repo"], r["method"]): r.get("model") for r in rows if r["status"] == "ok"}
    both = sorted({repo for repo, m in ok if (repo, "baseline") in ok and (repo, "agent") in ok
                   and ok[(repo, "baseline")] == ok[(repo, "agent")]})
    summary = []
    mixed = sorted({repo for repo, m in ok if (repo, "baseline") in ok and (repo, "agent") in ok}
                   - set(both))
    if mixed:
        summary.append(f"**Not compared** (baseline and agent used different models; re-run both "
                       f"with one --provider): {', '.join(mixed)}\n")
    problems = [r for r in rows if r["status"] != "ok"]
    if problems:
        summary.append("**Not counted in the averages** (re-run these):")
        for r in problems:
            why = (r["problems"][0].splitlines()[0] if r["problems"] else "")[:160]
            summary.append(f"- {r['repo']} / {r['method']}: {r['status']}. {why}")
        summary.append("")
    no_mut = [r for r in rows if r["status"] == "ok" and not (r.get("mutation") or {}).get("score")
              and any(p.startswith("mutation testing failed") for p in r["problems"])]
    if no_mut:
        summary.append("**Mutation score missing** (re-run these):")
        for r in no_mut:
            why = next(p for p in r["problems"] if p.startswith("mutation testing failed"))
            summary.append(f"- {r['repo']} / {r['method']}: {why.splitlines()[0][:200]}")
        summary.append("")
    # Averages are per model: numbers from different models are never averaged together.
    by_model: dict[str, list[str]] = {}
    for repo in both:
        by_model.setdefault(str(ok[(repo, "agent")]), []).append(repo)
    for model, repos in sorted(by_model.items()):
        summary.append(f"\n### {model}\n")
        mine_rows = [r for r in rows if r["repo"] in repos and str(r.get("model")) == model]
        for method in ("baseline", "agent"):
            mine = [r for r in mine_rows if r["method"] == method]
            summary.append(f"- **{method}** ({len(mine)} repos, averages): mutation score {_avg_mut(mine)}, "
                           f"coverage {_avg(mine, 'coverage'):.0f}%, pass rate {_avg(mine, 'pass_rate'):.0f}%, "
                           f"{sum(r['tests'] for r in mine)} tests, cost ₹{sum(r['cost_inr'] or 0 for r in mine):.2f}")
        b = [r for r in mine_rows if r["method"] == "baseline"]
        a = [r for r in mine_rows if r["method"] == "agent"]
        has_mut = lambda r: bool(r.get("mutation") and r["mutation"].get("score") is not None)  # noqa: E731
        mut_repos = sorted({r["repo"] for r in b if has_mut(r)} & {r["repo"] for r in a if has_mut(r)})
        mb = [r for r in b if r["repo"] in mut_repos]
        ma = [r for r in a if r["repo"] in mut_repos]
        summary.append(
            f"\n**Mutation score (how many injected bugs the tests catch): baseline {_avg_mut(mb)} → "
            f"TestPilot {_avg_mut(ma)}** (on {', '.join(mut_repos) or 'no repos yet'}). Coverage {_avg(b, 'coverage'):.0f}% → {_avg(a, 'coverage'):.0f}%, "
            f"tests {sum(r['tests'] for r in b)} → {sum(r['tests'] for r in a)}, "
            f"pass rate {_avg(b, 'pass_rate'):.0f}% → {_avg(a, 'pass_rate'):.0f}% "
            f"(same {len(repos)} repos, from scratch, {model}).")
    models = ", ".join(sorted({str(r.get("model")) for r in rows}))
    return (f"## Results ({models})\n\n" + "\n".join(lines) + "\n\n" + "\n".join(summary) +
            "\n\nMutation score = share of small injected bugs (mutmut) that make at least one test fail; "
            "it shows whether tests check behaviour, not just run lines. Coverage and mutation score are "
            "measured on the selected modules with the repo's own tests removed. "
            "Pass rate = passed / tests that ran.\n")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Evaluate TestPilot vs a one-shot baseline.")
    p.add_argument("repos", nargs="*", help="repo names from repos.json, or 'all'")
    p.add_argument("--provider", choices=PROVIDERS, default="gemini")
    p.add_argument("--model")
    p.add_argument("--method", choices=("both", "agent", "baseline"), default="both")
    p.add_argument("--max-cost", type=float, default=DEFAULT_MAX_COST,
                   help=f"US dollars per repo per method (default {DEFAULT_MAX_COST})")
    p.add_argument("--max-tokens", type=int, default=None,
                   help="tokens (in + out) per repo per method; defaults to "
                        f"{FREE_TOKEN_BUDGET:,} for groq and 300,000 for ollama, "
                        "where cost is always $0")
    p.add_argument("--no-mutation", action="store_true", help="skip mutation testing (faster)")
    p.add_argument("--no-draft", action="store_true",
                   help="agent: start from nothing instead of a one-shot draft per module")
    p.add_argument("--no-kill-mutants", action="store_true",
                   help="agent: skip the mutation-guided repair round")
    p.add_argument("--sandbox", choices=("auto", "docker", "local"), default="auto")
    p.add_argument("--verbose", action="store_true", help="print every agent step")
    p.add_argument("--rescore", action="store_true",
                   help="no LLM calls: mutation-test the tests a saved run left in its workspace "
                        "again (after a harness fix)")
    p.add_argument("--list", action="store_true")
    p.add_argument("--table", action="store_true", help="print the results table and exit")
    args = p.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    repos = load_repos()
    if args.list:
        for r in repos:
            print(f"{r['name']:<12} {r['url']} @ {r['tag']}")
        return 0
    if args.table or not args.repos:
        table = results_table()
        print(table)
        if RESULTS.exists():
            (RESULTS / "RESULTS.md").write_text(table, encoding="utf-8")
        return 0

    names = [r["name"] for r in repos] if args.repos == ["all"] else args.repos
    unknown = [n for n in names if n not in {r["name"] for r in repos}]
    if unknown:
        print(f"Unknown repo(s): {', '.join(unknown)}. Use --list to see them.", file=sys.stderr)
        return 2

    if args.rescore:
        try:
            runner = make_runner("docker", warn=lambda m: print(m, file=sys.stderr))
            runner.ensure_image()
        except SandboxError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
        methods = ["baseline", "agent"] if args.method == "both" else [args.method]
        for name in names:
            repo = next(r for r in repos if r["name"] == name)
            for method in methods:
                rescore(repo, method, runner)
        table = results_table()
        (RESULTS / "RESULTS.md").write_text(table, encoding="utf-8")
        print("\n" + table)
        return 0

    try:
        require_key(args.provider, load_env_file())
        runner = make_runner(args.sandbox, warn=lambda m: print(m, file=sys.stderr))
        if isinstance(runner, DockerRunner):
            runner.ensure_image()
    except (MissingKeyError, SandboxError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    provider = make_provider(args.provider, args.model)
    max_tokens = args.max_tokens
    if max_tokens is None and args.provider in FREE_PROVIDERS:
        max_tokens = TOKEN_BUDGETS.get(args.provider, FREE_TOKEN_BUDGET)
    methods = ["baseline", "agent"] if args.method == "both" else [args.method]

    for name in names:
        repo = next(r for r in repos if r["name"] == name)
        for method in methods:
            result = run_method(method, repo, provider, runner, args.max_cost,
                                not args.no_mutation, args.verbose, kill=not args.no_kill_mutants,
                                max_tokens=max_tokens, draft=not args.no_draft)
            code = account_problem(result["problems"]) if not result["llm_calls"] else None
            if code:
                print(f"\nStopping: {ACCOUNT_PROBLEMS[code]}", file=sys.stderr)
                return 2
            fatal = next((e for e in result["problems"] if e.startswith("crashed: ContextTooSmall")), None)
            if fatal:
                print("\nStopping: " + fatal.split(": ", 2)[-1], file=sys.stderr)
                return 2

    table = results_table()
    (RESULTS / "RESULTS.md").write_text(table, encoding="utf-8")
    print("\n" + table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
