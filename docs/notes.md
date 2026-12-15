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

## Later: project website / demo page checklist

For the Week 6 landing page (not the CLI): no horizontal scroll or mobile overflow, mobile menu,
every page mobile-optimized, favicon, page titles and meta descriptions, clickable logo, clickable
email/phone, working footer links and buttons, no broken links, custom 404 page, current copyright
year, compressed images, success and error messages on forms, no placeholder text, no unused nav items.
