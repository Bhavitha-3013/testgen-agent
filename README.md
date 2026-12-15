# TestPilot (`testgen-agent`)

An autonomous agent that writes pytest unit tests for Python code. The agent loop,
tools and logging are hand-built, with no LangChain or CrewAI, so every step is visible and testable.

> Status: **Week 2 done.** The agent writes tests, runs them in a locked-down Docker container,
> and reads structured results like "5 passed, 2 failed, coverage 63%".
> Self-repair, quality filters, cost tracking and evals come in Weeks 3 to 5.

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

### The sandbox (`harness/sandbox.py`)

Generated tests are untrusted code, so they run in a throwaway Docker container:

- the repo is mounted **read-only**, so a test can't change source files
- **no network** (`--network none`), non-root user, all Linux capabilities dropped
- 512 MB memory, 1 CPU, 256 processes, and a hard timeout (default 120 s)

`pytest-json-report` and `pytest-cov` write JSON reports to a separate temporary folder, and
`harness/results.py` turns them into the summary the agent reads. If Docker isn't running,
`--sandbox auto` (the default) falls back to running pytest locally and prints a warning.

The loop talks to models through a small provider interface (`harness/providers/base.py`),
so the same loop runs on Claude, OpenAI or Gemini. A `scripted` provider replays a fixed
list of tool calls, for working on the loop with no API key and no cost.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 0. Check the Docker sandbox (builds the image on first run)
python cli.py --check-docker

# 1. Offline demo (no API key): exercises every tool end to end
python cli.py examples/practice_repo --provider scripted

# 2. Real run. Copy .env.example to .env and fill in ONE key, e.g. GEMINI_API_KEY=AIza...
#    (Windows PowerShell: copy .env.example .env   then: notepad .env)
python cli.py examples/practice_repo --target calculator.py:divide                      # Claude
python cli.py examples/practice_repo --target string_utils.py:slugify --provider gemini
python cli.py examples/practice_repo --target calculator.py:clamp --provider openai --model gpt-4o-mini
```

Options: `--model`, `--max-steps` (default 15), `--sandbox auto|docker|local`, `--test-timeout`,
`--quiet`, `--log-dir` (default `runs/`). At the end it runs the whole `tests/` folder once and
prints a line like `Final check of tests/ (docker): 5 passed, 2 failed, coverage 63%`.
Exit code is 0 only when a test file was written and its last run passed.

Run the harness's own tests:

```bash
python -m pytest
```

## Layout

```
testgen-agent/
├── harness/
│   ├── agent_loop.py     # core loop + system prompt
│   ├── tools.py          # list_files, read_file, write_test_file, run_tests
│   ├── providers/        # Claude, OpenAI/Gemini, scripted (fake) adapters
│   ├── tracker.py        # step logs, tokens, JSON run log
│   ├── sandbox.py        # Docker (or local) test runner
│   ├── results.py        # pytest-json-report + coverage JSON -> summary
│   └── context.py        # Week 4: code context selection
├── sandbox/Dockerfile    # image tests run in
├── evals/                # Week 5: repos.json, run_eval.py
├── examples/practice_repo/   # calculator.py + string_utils.py, no tests
├── tests/                # tests for the harness itself
├── docs/notes.md         # problems hit + what I learned
└── cli.py
```

## Roadmap

- [x] Week 0: repo scaffold, practice module
- [x] Week 1: core agent loop, 4 tools, max-step limit, step logging
- [x] Week 2: pytest-json-report, pytest-cov, Docker sandbox
- [ ] Week 3: self-repair, quality filters for useless tests
- [ ] Week 4: AST-based context selection, cost tracking
- [ ] Week 5: evaluation on 5 repos vs. a one-shot baseline
- [ ] Week 6: polished CLI, results, demo
