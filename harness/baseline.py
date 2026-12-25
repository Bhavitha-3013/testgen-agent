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


PART_CHARS = 16_000  # a part of a module that fits one free-tier request (Groq: 8,000 tokens)

PART_NOTE = """
This is part {part} of {parts} of the module (the file was too big for one request). Only write
tests for the functions shown here.
"""


def is_too_large(exc: Exception) -> bool:
    return getattr(exc, "status_code", None) == 413


def split_source(source: str, max_chars: int = PART_CHARS) -> list[str]:
    """Cut a module into parts of at most ~max_chars, at function boundaries.

    Each part starts with the module's imports; a long class is cut between methods and each
    piece repeats the `class ...:` line, so every part reads like real code.
    """
    if len(source) <= max_chars:
        return [source]
    import ast
    lines = source.splitlines()
    tree = ast.parse(source)

    def text(a: int, b: int) -> str:  # 1-based, inclusive
        return "\n".join(lines[a - 1:b])

    def start(node) -> int:
        return min([d.lineno for d in getattr(node, "decorator_list", [])] + [node.lineno])

    header = "\n".join(text(start(n), n.end_lineno) for n in tree.body
                       if isinstance(n, (ast.Import, ast.ImportFrom)))
    pieces: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        body = text(start(node), node.end_lineno)
        if isinstance(node, ast.ClassDef) and len(body) > max_chars // 2 and node.body:
            first = start(node.body[0])
            class_line = text(start(node), first - 1)
            for item in node.body:
                pieces.append(class_line + "\n    # ...\n" + text(start(item), item.end_lineno))
        else:
            pieces.append(body)
    parts: list[str] = []
    current = ""
    for piece in pieces:
        if current and len(header) + len(current) + len(piece) > max_chars:
            parts.append(header + "\n\n" + current)
            current = ""
        current += ("\n\n" if current else "") + piece
    if current:
        parts.append(header + "\n\n" + current)
    return parts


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
        stem = re.sub(r"[^a-zA-Z0-9]+", "_", module.removesuffix(".py")).strip("_").removeprefix("src_")
        try:
            _one_shot(provider, repo_root, module, [source], stem, tracker, result, log)
        except FatalProviderError:
            raise
        except Exception as exc:
            if not is_too_large(exc):
                message = provider.describe_error(exc)  # one failed call shouldn't stop the rest
                log(f"  {module}: {message}")
                result.failed_modules.append(module)
                result.errors.append(f"{module}: {message[:500]}")
                continue
            # too big for one request (free tiers): same prompt, one call per part of the file
            parts = split_source(source)
            log(f"  {module}: too big for one request, sending it in {len(parts)} parts")
            try:
                _one_shot(provider, repo_root, module, parts, stem, tracker, result, log)
            except FatalProviderError:
                raise
            except Exception as exc2:
                message = provider.describe_error(exc2)
                log(f"  {module}: {message}")
                result.failed_modules.append(module)
                result.errors.append(f"{module}: {message[:500]}")
    return result


def _one_shot(provider: LLMProvider, repo_root: Path, module: str, parts: list[str], stem: str,
              tracker: Tracker, result: BaselineResult, log) -> None:
    for number, part in enumerate(parts, 1):
        note = PART_NOTE.format(part=number, parts=len(parts)) if len(parts) > 1 else ""
        provider.start(SYSTEM, PROMPT.format(module=module, import_path=import_path(module),
                                             source=part) + note, [])
        t0 = tracker.step_started(1, 1)
        turn = provider.next_turn()
        tracker.model_replied(1, turn, t0)
        path = f"tests/test_{stem}{'' if number == 1 else '_part' + str(number)}.py"
        (repo_root / path).write_text(extract_code(turn.text), encoding="utf-8")
        result.files_written.append(path)
        log(f"  {module} -> {path}")
