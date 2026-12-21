"""The comparison point for evaluation: ask the LLM once, no loop.

For each module: send the whole file, ask for a complete pytest file, save whatever comes
back. No tools, no test runs, no repair, no quality filter. This is what "just ask ChatGPT
to write tests" looks like, so the agent has to beat it to be worth its extra steps.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from harness.context import import_path
from harness.providers.base import FatalProviderError, LLMProvider
from harness.tracker import Tracker

SYSTEM = "You are an expert Python developer who writes pytest unit tests."

PROMPT = """\
Write a complete pytest test file for the Python module below, aiming for high coverage.
The module is `{module}`; import it as `{import_path}` (the repository root is on sys.path).
Tests run with no network and a read-only repository; use pytest's tmp_path for files.
Never sleep or wait for real time in tests; mock time instead (each test is killed after 10 s).
Reply with only the code, in one ```python block.

```python
{source}
```
"""


@dataclass
class BaselineResult:
    files_written: list[str] = field(default_factory=list)
    failed_modules: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S)
    return max(blocks, key=len) if blocks else text


def run_baseline(provider: LLMProvider, repo_root: Path, modules: list[str],
                 tracker: Tracker, log=print) -> BaselineResult:
    result = BaselineResult()
    (repo_root / "tests").mkdir(exist_ok=True)
    for module in modules:
        if tracker.over_budget:
            log("Stopping baseline: reached the cost limit.")
            break
        tracker.module = module
        source = (repo_root / module).read_text(encoding="utf-8")
        provider.start(SYSTEM, PROMPT.format(module=module, import_path=import_path(module),
                                             source=source), [])
        t0 = tracker.step_started(1, 1)
        try:
            turn = provider.next_turn()
        except FatalProviderError:
            raise
        except Exception as exc:  # one failed call shouldn't stop the whole baseline
            message = provider.describe_error(exc)
            log(f"  {module}: {message}")
            result.failed_modules.append(module)
            result.errors.append(f"{module}: {message[:500]}")
            continue
        tracker.model_replied(1, turn, t0)
        stem = re.sub(r"[^a-zA-Z0-9]+", "_", module.removesuffix(".py")).strip("_").removeprefix("src_")
        path = f"tests/test_{stem}.py"
        (repo_root / path).write_text(extract_code(turn.text), encoding="utf-8")
        result.files_written.append(path)
        log(f"  {module} -> {path}")
    return result
