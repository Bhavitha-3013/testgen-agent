# TestPilot (`testgen-agent`)

An autonomous agent that writes pytest unit tests for Python code. The agent loop,
tools and logging are hand-built, with no LangChain or CrewAI, so every step is visible and testable.

> **Result:** TestPilot's tests caught 70% of injected bugs vs 63% for a one-shot baseline, on 3
> open-source repos (one run each, free Groq model), and 100% of its tests pass vs 83%. See
> [Results](#results) and [Limitations](#limitations). Website: **https://bhavitha-3013.github.io/testgen-agent/** (source in [`site/`](site/)).

## Architecture

```mermaid
flowchart LR
    R[Python repo] --> D[Draft<br/>one call per module]
    D --> C1[Clean-up<br/>drop failing and weak tests]
    C1 --> G[Find gaps<br/>coverage + ast]
    G --> A[Agent loop<br/>fills gaps, a few functions at a time]
    A --> M[Mutant round<br/>tests aimed at surviving mutants]
    M --> C2[Final clean-up<br/>keep passing tests]
    C2 --> T[tests/ + run log + cost]

    A <-->|list_files, read_file,<br/>write_test_file, run_tests| S[(Docker sandbox<br/>read-only, no network)]
    A <--> L{{LLM provider<br/>Groq, Ollama, Claude,<br/>OpenAI, Gemini}}
```

Every LLM call goes through one provider interface (`harness/providers/`); every test run goes
through the sandbox (`harness/sandbox.py`); every step, token and rupee is logged (`harness/tracker.py`).

## How it works

```
             ┌──────────── agent_loop.py ────────────┐
 task ──▶    │ 1. send history + tool specs to LLM    │
             │ 2. LLM replies with tool calls ──────┐ │
             │ 3. Toolbox runs them (tools.py)      │ │
             │ 4. results go back to the LLM  ◀─────┘ │
             │ repeat until no tool call or max steps │
             └────────────────────────────────────────┘
                     │ every step logged (tracker.py)
                     ▼
               console + runs/run_<time>.json
```

| Tool | What it does | Safety |
|---|---|---|
| `list_files` | Lists repo files recursively | Paths must stay inside the repo |
| `read_file` | Returns a file with line numbers | Inside the repo, 50 KB cap |
| `write_test_file` | Creates `tests/**/test_*.py` | Can never touch source files |
| `run_tests` | Runs pytest in the sandbox; returns pass/fail counts, each failure's error, coverage per file with uncovered lines | Docker: read-only repo, no network, CPU/memory limits, timeout |

### Whole-repo mode and context selection (`harness/planner.py`, `harness/context.py`)

Without `--target`, TestPilot plans the work itself instead of letting the model read whole files:

0. **Draft first** (`harness/draft.py`): each module that isn't fully covered gets one one-shot
   call ("write a complete test file"). The quality filter drops tests that can't catch bugs and
   the harness deletes the ones that fail. In evaluation a single call like this got more tests
   and a higher mutation score than the agent's whole budget, so the agent now builds on it.
   `--no-draft` turns this off.
1. Runs the existing tests once to get a coverage baseline.
2. Uses Python's `ast` module to map uncovered lines to the functions they belong to.
3. For each module, in batches of 5 functions, starts a fresh short conversation whose prompt
   holds only: the module's imports and import path, the class header and `__init__`, the target
   function with uncovered lines marked `>>`, and the functions/methods it calls.
4. Modules that import packages the sandbox doesn't have (e.g. `numpy`) are skipped and left out
   of coverage, so the numbers stay honest.

### Cost tracking (`harness/tracker.py`, `harness/pricing.py`)

Every model call records tokens and cost. The run ends with a table per module in US dollars and
rupees, and the JSON log in `runs/` has per-call and per-module costs. `--max-cost 0.25` stops the
run when it has spent $0.25. Prices live in `harness/pricing.py`; override them with
`PRICE_INPUT_PER_M` / `PRICE_OUTPUT_PER_M`, and the rupee rate with `USD_TO_INR`, in `.env`.

## Results

Groq free tier, `openai/gpt-oss-120b`, December 2026. Each repo started from scratch (its own
tests removed); coverage and mutation score are measured on the selected modules only.

| Repo | Method | Mutation score (killed/checked) | Coverage | Tests | Pass rate |
|---|---|---:|---:|---:|---:|
| inflection | baseline | 58% (247/425) | 99% | 10 | 90% |
| inflection | TestPilot | 58% (248/425) | 99% | 79 | 100% |
| tinydb | baseline | 71% (45/63) | 86% | 78 | 80% |
| tinydb | TestPilot | **82%** (52/63) | 83% | 90 | 100% |
| semver | baseline | 60% (391/647) | 92% | 49 | 80% |
| semver | TestPilot | **68%** (443/647) | 87% | 58 | 100% |
| **Average** | baseline | 63% | 92% | 137 in total | 83% |
| **Average** | TestPilot | **70%** | 90% | 227 in total | **100%** |

Mutation score = share of small injected bugs (mutmut) that make at least one test fail. It shows
whether tests check behaviour, not just run lines. For the baseline, failing tests are left out
before mutation testing (mutmut needs a passing suite).

What this does and doesn't show:

- TestPilot caught more injected bugs on tinydb (+11 points) and semver (+8). inflection is a tie.
- Every TestPilot test passes; 17% of the baseline's tests fail.
- Coverage is slightly **lower** for TestPilot (90% vs 92% on average): its clean-up deletes tests
  that fail or add nothing, and some of those covered lines.
- Each number is from **one run**. The one-shot baseline varies a lot between runs, so small
  differences may not hold.
- The three repos were run on slightly different versions of TestPilot while it was being fixed
  (split prompts for big files, the hold-out rule, the mutmut fix). semver was scored again
  afterwards with `--rescore` (no new LLM calls), and its TestPilot tests were made before the fix
  that keeps one broken test file from stopping the clean-up.
- The mutant round is **held out** from the scored modules, so it did not raise these scores.
- Two more repos in `evals/repos.json` (parse, schedule) have no valid run yet.

An earlier run with Gemini 3.5 Flash-Lite (before draft-first and mutation-guided repair) gave
54% vs 56% mutation score, which is what led to the draft-first design.

### Mutation-guided repair (`harness/mutants.py`)

After the normal run, mutmut (in Docker) makes small changes to each module, and up to 8 changes
that no test notices are shown to the agent as diffs. It writes a `tests/test_<module>_mutants.py`
with tests that pass on the real code and fail on the changed code. The prompts also ask for exact
expected values, boundary cases (`x > 10` -> test 10 and 11) and `pytest.raises(..., match=...)`.

In the eval, the modules the mutation score is measured on are **held out**: the mutant round only
works on the other modules, so it can't raise the reported score directly (showing the agent the
exact mutants it is graded on would inflate it). On a repo whose only module is scored
(inflection) the round has nothing to do. Score gains in the eval come from the draft,
gap-filling and clean-up. Turn the round off with `--no-kill-mutants`.

### Evaluation (`evals/run_eval.py`)

Five small, dependency-free open-source repos, pinned to release tags (`evals/repos.json`):
tinydb, inflection, semver, parse, schedule. Each repo is tested **from scratch** (its own tests
removed) by two methods on the same modules:

- **baseline**: ask the LLM once per module (whole file in, test file out); no tools, no runs, no repair
- **agent**: TestPilot (one-shot draft, then planner, minimal context, sandboxed runs, self-repair,
  quality filters, mutant round); `--no-draft` for the agent without the draft

Measured: coverage, number of tests, pass rate, mutation score (`mutmut`, run inside the Docker
sandbox on a few modules), LLM calls, cost in $ and ₹, and time. Each repo has a cost cap
(default $0.25 per method).

```bash
python evals/run_eval.py --list
python evals/run_eval.py tinydb --provider gemini     # one repo at a time
python evals/run_eval.py all --provider gemini        # all five
python evals/run_eval.py inflection --provider groq   # free (one repo per day on Groq's free tier)
python evals/run_eval.py --table                      # rebuild evals/results/RESULTS.md
python evals/run_eval.py semver --rescore             # mutation-test a saved run's tests again, no LLM calls
python cli.py ../tinydb --from-scratch --provider gemini --kill-mutants   # single run with the mutant round
```

### Quality control (`harness/quality.py`, `harness/curator.py`)

The harness, not the prompt, decides which tests survive:

1. **Rejected at write time:** a file is refused if any test has no assertion, only trivial ones
   (`assert True`, `assert x == x`), or only checks mocks. The model gets the reasons and rewrites it.
2. **Self-repair, max 3 attempts:** failures go back to the model with the exact error. A test that
   fails a 4th time is deleted automatically.
3. **Delete what still fails:** after the agent finishes, every test runs once; failing tests are
   deleted. Passing tests are kept even when they cover the same lines as another test, because
   different inputs catch different bugs (pruning them lowered the mutation score in evaluation).
   `--prune-redundant` restores the old "must add new line coverage" rule, using per-test
   coverage (`--cov-context=test`). Tests that existed before the run are never modified.
4. A final run confirms nothing fails and prints `Coverage: 0% -> 85%`.

### The sandbox (`harness/sandbox.py`)

Generated tests are untrusted code, so they run in a throwaway Docker container:

- the repo is mounted **read-only**, so a test can't change source files
- **no network** (`--network none`), non-root user, all Linux capabilities dropped
- 512 MB memory, 1 CPU, 256 processes, and a hard timeout (default 120 s)

`pytest-json-report` and `pytest-cov` write JSON reports to a separate temporary folder, and
`harness/results.py` turns them into the summary the agent reads. If Docker isn't running,
`--sandbox auto` (the default) falls back to running pytest locally and prints a warning.

The loop talks to models through a small provider interface (`harness/providers/base.py`),
so the same loop runs on Claude, OpenAI, Gemini, Groq or Ollama. A `scripted` provider replays a
fixed list of tool calls, for working on the loop with no API key and no cost.

### Free providers

| `--provider` | What you need | Limits |
|---|---|---|
| `groq` | free key from https://console.groq.com/keys (no card), `GROQ_API_KEY=` in `.env` | `openai/gpt-oss-120b`: 30 requests/min, 8,000 tokens/min, 200,000 tokens/day |
| `ollama` | [Ollama](https://ollama.com/download) installed, `ollama pull qwen3:8b` (or `qwen3:4b` with 8 GB RAM), and **Context length set to 16k** in Ollama's settings (the default 4k silently cuts prompts; the harness detects this and stops) | none, but slow on a laptop CPU: one repo can take a few hours |

Groq also refuses any single request over 8,000 tokens (HTTP 413), on every free model. So for
Groq the harness sends 2 functions per conversation, shorter code context, partial file reads
(`read_file` takes `start_line`/`end_line`), and trims the history before each call.

Free calls cost $0, so `--max-cost` can't stop a run; use `--max-tokens` instead. The eval uses
90,000 tokens per repo per method on Groq, so baseline + agent for one repo fits in Groq's
daily allowance, and 300,000 on Ollama, which has no daily limit. Groq calls are paced to stay under its per-minute limits; if the daily
limit runs out, the run stops with a message saying to continue tomorrow.

## Use it in your browser

`web.py` opens the landing page on your own computer, with a box for your code. Paste Python code, or
choose a folder in the full app (`/app/`), click **Run Test Agent**, and watch the functions being
worked on light up in your code. At the end every line is marked as tested or not, next to the finished
tests, the coverage and what was thrown away.

Windows PowerShell, in the `testgen-agent` folder, with Docker Desktop running:

```powershell
python -m pip install -r requirements.txt     # first time only
python web.py
```

Your browser opens http://127.0.0.1:8765. Keep the PowerShell window open while you use the page, and
press Ctrl+C in it when you're done. If Docker or the key in `.env` is missing, the page says what to do.
**Load Demo** needs Docker but no key: its test code is prepared in advance, and the test runs,
coverage and clean-up are real.

- It runs `cli.py` for you, with Groq by default. For another provider: `python web.py --provider gemini`.
- On Groq's free tier a run pauses often (8,000 tokens a minute). The page shows a clock, the current
  step and a countdown for each pause, so you can tell it is still working.
- Only your computer can open the page. Your Python code does go to the AI provider.
- It works on a copy in `runs/web/`, so your own folder is never changed. Files starting with a dot
  (such as `.env`) and `venv` folders are not copied.

### The online version

https://bhavitha-3013.github.io/testgen-agent/ runs the same agent with nothing to install. There is no
server: Python itself runs in the visitor's browser ([Pyodide](https://pyodide.org)), with the code in
`harness/` used as it is. `harness/browser.py` swaps in the parts a browser doesn't have.

- **Load Demo** needs no key. Its test code is prepared in advance; the test runs, coverage and clean-up are real.
- **Your own code** needs a free key from Groq or Google Gemini. The key stays in your browser tab (closing
  the tab removes it) and goes only to that AI service.
- **There is no Docker sandbox online.** The tests run in a background worker inside the tab. They can't reach
  your files, and a Content-Security-Policy only lets them connect to this site and the two AI services.
- Code that needs threads, subprocesses or extra packages can't be tested there. Use `python web.py` for
  the Docker sandbox.

To build and try the website on your own computer:

```bash
python scripts/build_site.py      # downloads Python for the browser (pinned) and writes _site/
python -m http.server 8080 --bind 127.0.0.1 --directory _site     # then open http://127.0.0.1:8080
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt          # add `pip install anthropic` for Claude

# 0. Check the Docker sandbox (builds the image on first run)
python cli.py --check-docker

# 1. Offline demo (no API key): exercises every tool end to end
python cli.py examples/practice_repo --provider scripted --target calculator.py:divide

# 2. Real run. Copy .env.example to .env and fill in ONE key, e.g. GEMINI_API_KEY=AIza...
#    (Windows PowerShell: copy .env.example .env   then: notepad .env)
python cli.py examples/practice_repo --provider gemini                  # whole repo

# 3. A real open-source repo (tinydb), ignoring its own tests, with a $0.25 budget
git clone --depth 1 --branch v4.9.0 https://github.com/msiemens/tinydb ../tinydb
python cli.py ../tinydb --from-scratch --provider gemini --max-cost 0.25
python cli.py examples/practice_repo --target calculator.py:divide                      # Claude
python cli.py examples/practice_repo --target string_utils.py:slugify --provider gemini
python cli.py examples/practice_repo --target calculator.py:clamp --provider openai --model gpt-4o-mini
```

Options: `--model`, `--max-steps` (default 15), `--sandbox auto|docker|local`, `--test-timeout`,
`--no-curate` (keep every test), `--max-cost`, `--from-scratch` (work on a copy without the repo's
tests), `--batch-size`, `--quiet`, `--log-dir` (default `runs/`). Leave out `--target` to test the
whole repo. At the end it prints coverage before -> after, a final check, and the cost table.
Exit code is 0 only when a test file was written and its last run passed.

Run the harness's own tests:

```bash
python -m pytest
```

## Limitations

- **Small evaluation.** Three repos (inflection, tinydb, semver), one run each. The one-shot
  baseline varies a lot between runs, so a few points of difference may not hold.
- **Not a clear win everywhere.** inflection is a tie, and average coverage is slightly lower for
  TestPilot (90% vs 92%).
- **Moving target.** The repos were run on slightly different versions of the code while bugs were
  being fixed; semver was re-scored afterwards with `--rescore` (same tests, no new LLM calls).
- **Pure Python only.** Modules that need packages the sandbox doesn't have (e.g. `numpy`) are
  skipped, and the sandbox has no network.
- **Free tier is slow.** On Groq's free tier the agent takes about 15 minutes per repo, and the
  daily token limit allows about one repo per day.
- **mutmut needs Docker on Windows**, and it skips decorated functions, so some code can't be scored.

## Challenges & what I learned

- **Check the measurement before believing the number.** A 0% mutation score on inflection and a
  missing one on semver were bugs in the measurement, not in the tests: once a docs file changed
  `sys.path`, once semver's own pytest config did. In both cases the tests ran the original code instead of mutmut's changed copy.
- **Passing is not checking.** My first version had a 100% pass rate but caught about as many bugs
  as one LLM call. Making mutation score the main metric showed the problem. The later gains came
  from drafting first, filling gaps and keeping every passing test, not from the mutant round, which
  added no tests for the scored modules.
- **An agent loop can waste its budget.** Re-sending history and whole files ate most tokens, so a
  single one-shot call often beat the whole loop. Fix: draft first, then let the agent fill only gaps.
- **Free models need engineering.** Groq's free tier refuses any request over 8,000 tokens and
  sometimes returns malformed tool calls. Pacing, splitting big files and retrying bad tool calls
  made a free model usable.
- **Don't score on what you trained on.** The mutant round is kept away from the modules the score
  is measured on, so the result isn't inflated.
- **Safety lives in code, not prompts.** Path checks, the tests-only write rule and the Docker
  sandbox don't depend on the model behaving.

More detail, week by week: [docs/notes.md](docs/notes.md).

## Layout

```
testgen-agent/
├── web.py                # the local web page: python web.py
├── webui/                # its HTML, CSS and JavaScript (no build step)
│   └── online/           # website only: runs the agent in the visitor's browser
├── scripts/build_site.py # puts the public website together
├── harness/
│   ├── webjobs.py        # one run started from the page: input checks, progress, result
│   ├── browser.py        # the online version: pytest and AI calls inside a browser
│   ├── agent_loop.py     # core loop + system prompt
│   ├── tools.py          # list_files, read_file, write_test_file, run_tests
│   ├── providers/        # Claude, OpenAI/Gemini, scripted (fake) adapters
│   ├── tracker.py        # step logs, tokens, JSON run log
│   ├── sandbox.py        # Docker (or local) test runner
│   ├── results.py        # pytest-json-report + coverage JSON -> summary
│   ├── quality.py        # reject no-assert / assert True / mock-only tests
│   ├── curator.py        # keep tests that pass AND add coverage
│   └── context.py        # Week 4: code context selection
├── sandbox/Dockerfile    # image tests run in
├── evals/                # repos.json, run_eval.py, results/
│                         # (harness/baseline.py is the one-shot comparison)
├── examples/practice_repo/   # calculator.py + string_utils.py, no tests
├── examples/shipping/        # the web page's example and demo
├── tests/                # tests for the harness itself
├── docs/notes.md         # problems hit + what I learned
├── site/                 # landing page; web.py serves it with a working code box, a static host without
└── cli.py
```

## Roadmap

- [x] Week 0: repo scaffold, practice module
- [x] Week 1: core agent loop, 4 tools, max-step limit, step logging
- [x] Week 2: pytest-json-report, pytest-cov, Docker sandbox
- [x] Week 3: self-repair, quality filters for useless tests
- [x] Week 4: AST-based context selection, cost tracking
- [x] Week 5: evaluation on 5 repos vs. a one-shot baseline
- [ ] Week 6: landing page and README (done), demo GIF, resume bullet
