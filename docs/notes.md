# Build notes

Problems I hit and what I learned. These become interview answers.

## Week 1

- **Provider differences.** Claude returns tool calls as `tool_use` content blocks and wants all
  results back in one user message; OpenAI-style APIs use `tool_calls` and one `tool` message per
  result. Solution: each provider keeps its own history, and the loop only sees `LLMTurn`/`ToolCall`.
- **Don't trust the model with safety.** Path checks and the "only write `tests/test_*.py`" rule live
  in `tools.py`, so a confused model gets an error message instead of overwriting source.
- **Tool errors are results, not crashes.** A bad path or bad arguments goes back to the model as an
  error so it can correct itself. Only API failures end the run.
- **A fake LLM makes the loop testable.** `ScriptedProvider` replays tool calls, so the loop has unit
  tests and a free end-to-end demo.
- **Models disappear.** My first Gemini run got a bare `404`: `gemini-2.5-flash` is closed to new
  users. Fixes: show the API's error body, and on a 404 list the models the key *can* use.
  Lesson: never hard-code a model without a way to override it (`--model`, `GEMINI_MODEL`).

## Week 2

- **Exit codes aren't enough.** "exit 1" doesn't tell the model *which* test failed or why.
  pytest-json-report gives each failure's node id and error; pytest-cov gives the uncovered lines,
  so the agent knows what to test next.
- **Import errors hide in "collectors".** A test file that fails to import has no test results at
  all, only a failed collector. Without reading those, the run looked like "0 tests" instead of an error.
- **Sandbox by default.** Read-only mount + `--network none` + resource limits. I proved each rule with
  a test that tries to break it (write to source, open a socket, sleep forever).
- **Don't measure the tests.** Coverage must omit `tests/`, or the number goes up just by adding test files.

## Week 3

- **"All tests pass" can be a lie.** `assert True`, no assert at all, or a test that only checks its
  own mocks always passes. These are caught with Python's `ast` module before the file is written.
- **Bound the repair loop.** Without a limit the model can rewrite the same broken test forever.
  After 3 repair attempts the harness deletes the test itself.
- **Per-test coverage.** `--cov-context=test` records which test ran each line, so one run tells me
  what each test adds. A greedy pass keeps tests that cover new lines.
- **Tradeoff I noticed:** line coverage calls `divide(10, 2)` and `divide(-9, 3)` duplicates, even
  though different inputs can catch different bugs. Mutation testing in Week 5 will measure whether
  dropping them hurts.
- **Never touch the user's tests.** Files in `tests/` that existed before the run are read-only.

## Week 4

- **Context is the main cost.** Re-sending whole files every step multiplies tokens. Sending only the
  target function, its class `__init__`, imports and callees keeps each prompt small, and fresh
  conversations per module stop the history from growing without limit.
- **Coverage lines -> functions.** coverage.py gives uncovered line numbers; `ast` gives each
  function's line range, so mapping one onto the other finds exactly what's untested.
- **Real repos fight back.** tinydb's `pytest.ini` adds its own `--cov` flags (fixed with
  `-o addopts=`), a parent folder's `pytest.ini` changed test ids (fixed with `--rootdir=.`), and one
  module needs `mypy`, which the no-network sandbox doesn't have (detected with `ast`, then skipped).
- **Money in two currencies.** Prices are per 1M tokens and change often, so they're in one table
  with `.env` overrides. `--max-cost` stops the run before it overspends.
- **First real run: 103 calls, ~6,600 input tokens per call, hit the $0.25 cap.** The trimmed context
  wasn't the problem; the *history* was. Every call resent every earlier test file the model wrote
  and every earlier test report (with coverage for all of tinydb's files). Fixes: keep only the latest
  turn in full, trim older tool results to 300 chars, replace old written files with a note, and
  report coverage only for the module being worked on.

## Week 5

- **A filter can be too strict.** The tinydb run refused 10 test files. Two false positives: helper
  checks like `assert_equal(...)` counted as "no assertions", and tests that mock a collaborator
  (a fake storage) and check how real code used it counted as "everything mocked". Now "everything
  mocked" means the test never calls real code, and a file keeps its good tests instead of being
  refused whole.
- **Compare against the simple thing.** The baseline is "send the module, ask once". If the agent
  doesn't beat that on coverage, pass rate and mutation score, its extra cost isn't worth it.
- **Coverage can be gamed; mutation score is harder to fool.** mutmut changes the code (e.g. `<` to
  `<=`) and checks that some test fails. It doesn't work natively on Windows, so it runs in the
  same Docker sandbox, on a copy of the repo.
- **A 0% mutation score was a measurement bug.** inflection's `docs/conf.py` does
  `sys.path.insert(0, '..')`. The baseline wrote a test for it, and importing it made every other test
  use the *original* code instead of mutmut's mutated copy, so no mutant was ever reached. Fixes:
  docs/examples/scripts aren't treated as source, and a mutmut run that reaches no verdicts is
  reported as "n/a" with an error instead of 0%. Lesson: when a number looks too good or too bad,
  check the measurement before believing it.
- **src/ layout looked like "no code".** With no tests, nothing is imported, and coverage.py only
  lists never-imported files that live inside packages. `src/` isn't a package, so semver's code was
  invisible and the agent had nothing to do. Fixes: also measure `--cov=src`, and treat any source
  module missing from the report as fully untested.
- **"It froze" is a feature request for visibility.** The schedule run looked stuck: a generated test
  could sleep (schedule is all about time), and SDK retries on rate limits are silent. Fixes: each
  test is killed after 10 s (pytest-timeout), the model is told to mock time, retries print
  "waiting N seconds", and evals print one line per step.
- **Lead with the right metric.** One-shot tests can hit 99% coverage with 74 tests and still catch
  few bugs. Mutation score measures whether tests check behaviour, so the table leads with it.
- **Pin everything.** Repos are pinned to release tags so the numbers can be reproduced.

## Week 5, part 2: stronger tests

- **Passing isn't the same as checking.** First results: TestPilot 100% pass rate vs 56% for the
  one-shot baseline, but mutation score only 56% vs 54%. Its tests ran the code but often asserted
  loosely (`> 0`, `is not None`), and the coverage-based cleanup dropped "duplicate" tests that
  actually checked different values.
- **Use the metric as feedback.** Surviving mutants are concrete diffs ("if you changed `==` to
  `!=`, no test would fail"), which is exactly the hint a model needs. They go back to the agent,
  and the resulting tests are protected from coverage-based cleanup.
- **My own cleanup was undoing the work.** Second run: baseline 74% mutation score, TestPilot 58%,
  with 194 vs 61 tests. Running the pipeline on the practice repo showed why: after the mutant round,
  the "must add new coverage" rule deleted the *earlier* tests, because the new mutant tests covered
  the same lines first. Line coverage is the wrong yardstick for "redundant". Now passing tests are
  kept by default; pruning is opt-in (`--prune-redundant`).
- **The budget decided which modules got tested.** The planner went module by module, biggest
  first, so with a $0.25 cap TestPilot ran out of money before reaching `tinydb/operations.py`, one of
  the two modules mutation score is measured on, and the mutant round never ran. Its mutants counted
  as "no tests". The baseline makes one call per module, so it always covers every module. Fixes: batches go
  round-robin (every module's first batch before anyone's second), and 30% of the budget is
  reserved for the mutant round.
- **One-shot results are noisy.** The baseline went from 94 to 194 tests between runs on the same
  repos, so single runs can't show small differences.
- **Know the leakage.** Showing mutmut's mutants and then scoring with mutmut overlaps; I report it
  as a caveat and keep `--no-kill-mutants` for an apples-to-apples comparison.

## Free providers (Groq, Ollama)

- **The provider interface paid off.** Groq and Ollama both speak the OpenAI API, so adding them
  was two small constructors, not new loop code.
- **Free tiers limit tokens, not just requests.** Groq allows 8,000 tokens a minute, so pacing by
  request count alone still hits 429s; the harness keeps a one-minute token log and waits before
  a call that would go over.
- **A daily limit is not a temporary error.** Backing off for minutes can't fix "200,000 tokens per
  day used up", so the harness stops with a clear message instead of retrying.
- **A $0 budget never stops.** With free models the cost cap does nothing, so budgets can also be
  set in tokens (`--max-tokens`).

## Draft first, then improve

- **Measure before believing the design.** On Groq, the agent spent its 90,000-token budget in 29
  calls and kept 9 tests (28% mutation score); one baseline call wrote 67 tests (56%). Each agent
  call re-sends code and history, so a loop is expensive per test.
- **Combine instead of choosing.** The agent now starts from the one-shot draft, deletes the draft
  tests that fail, and spends its loop only on what the draft missed plus the mutant round. The
  loop is for checking and fixing, not for typing every test.
- **Report it honestly.** The agent's result now contains the baseline's tests, so "agent beats
  baseline" partly measures the extra steps on top; `--no-draft` keeps the old comparison.

## Hold out what you score

- On tinydb (Groq), TestPilot reached 82% vs the baseline's 71% (52 vs 45 of 63 mutants). The
  mutant round only worked on `table.py`, which isn't scored, so the gain came from the draft,
  gap-filling and clean-up, not from seeing the scored mutants.
- The eval now makes that a rule: the mutant round never runs on the scored modules (they are a
  held-out set). Showing the agent the exact mutants it is graded on would inflate the score.
- Before the rule, inflection's round did run on its scored file (`inflection/__init__.py`, 8
  mutants shown) but kept no tests, so its 58% wasn't helped by it. From now on that round is
  skipped, because inflection's only module is scored.
- So the mutant round can't explain any score gain in this eval; it is a feature for real use
  (`--kill-mutants`), not a reason the numbers went up.

## Check the metric can see the code

- semver's mutation score was missing for both methods: mutmut 3 skips decorated functions, and
  14 of the 15 functions in `_deprecated.py` carry `@deprecated`, so there was nothing to test.
  semver is now scored on `version.py` (28 undecorated functions). Lesson: before choosing a
  module to measure, check the tool can actually produce mutants for it.
- `version.py` (35,000 characters) is too big for one Groq request (HTTP 413). The baseline and
  the draft now fall back to the same prompt sent in parts, cut at function boundaries, so
  neither method loses the module just because of the free tier.

## Later: project website / demo page checklist

For the Week 6 landing page (not the CLI): no horizontal scroll or mobile overflow, mobile menu,
every page mobile-optimized, favicon, page titles and meta descriptions, clickable logo, clickable
email/phone, working footer links and buttons, no broken links, custom 404 page, current copyright
year, compressed images, success and error messages on forms, no placeholder text, no unused nav items.

## The repo's own pytest config can hide mutants

semver's `.pytest.ini` has `pythonpath = src tests`. Under mutmut that put the original
`src/` ahead of mutmut's mutated copy, so every test ran the unmutated code and mutmut
reported "could not find any test case for any mutant". mutmut now runs pytest with
`-o pythonpath=` as well as `-o addopts=`. Checked on semver 3.2.1 in Docker: 0 mutants
tested before, 65 of 647 killed after (with only two small tests).

Also: one test file that fails to import used to stop pytest's whole run, so the clean-up
saw no results, kept nothing and left failing tests behind. Every run now passes
`--continue-on-collection-errors`.

`python evals/run_eval.py semver --rescore` mutation-tests the tests a saved run left in
`runs/eval-workspaces/` again, with no LLM calls.
