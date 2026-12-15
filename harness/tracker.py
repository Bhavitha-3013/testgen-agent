"""Step logging and token tracking.

Week 1: print every step to the console, count tokens, save a JSON run log.
Week 4 will add cost per call and per module.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PREVIEW_CHARS = 300


def _preview(value: Any, limit: int = PREVIEW_CHARS) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    text = text.replace("\n", "\\n")
    return text if len(text) <= limit else text[:limit] + f"... (+{len(text) - limit} chars)"


@dataclass
class StepRecord:
    step: int
    input_tokens: int
    output_tokens: int
    model_text: str
    stop_reason: str
    tool_calls: list[dict] = field(default_factory=list)
    seconds: float = 0.0


class Tracker:
    def __init__(self, verbose: bool = True, color: bool = True) -> None:
        self.verbose = verbose
        self.color = color
        self.steps: list[StepRecord] = []
        self.started = time.monotonic()
        self.meta: dict[str, Any] = {}

    # ---- console -----------------------------------------------------------
    def _c(self, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.color else text

    def _print(self, text: str = "") -> None:
        if self.verbose:
            print(text, flush=True)

    def run_started(self, **meta: Any) -> None:
        self.meta = meta
        self._print(self._c("1", "TestPilot run") + "  " +
                    "  ".join(f"{k}={v}" for k, v in meta.items()))

    def step_started(self, step: int, max_steps: int) -> float:
        self._print()
        self._print(self._c("1;36", f"── step {step}/{max_steps} " + "─" * 40))
        return time.monotonic()

    def model_replied(self, step: int, turn: Any, t0: float) -> StepRecord:
        record = StepRecord(step, turn.input_tokens, turn.output_tokens,
                            turn.text, turn.stop_reason, seconds=time.monotonic() - t0)
        self.steps.append(record)
        self._print(self._c("2", f"  llm: {turn.input_tokens} in / {turn.output_tokens} out "
                                 f"tokens, stop={turn.stop_reason}"))
        if turn.text.strip():
            self._print(f"  says: {_preview(turn.text.strip())}")
        return record

    def tool_ran(self, record: StepRecord, call: Any, result: Any, seconds: float) -> None:
        record.tool_calls.append({
            "name": call.name, "arguments": call.arguments,
            "is_error": result.is_error, "result": result.content, "seconds": round(seconds, 3),
        })
        args = {k: (f"<{len(v)} chars>" if k == "content" else v)
                for k, v in call.arguments.items()}
        self._print(f"  {self._c('33', '→ ' + call.name)}({_preview(args, 120)})")
        mark = self._c("31", "✗ error") if result.is_error else self._c("32", "✓")
        self._print(f"    {mark} {_preview(result.content, 400)}")

    def run_finished(self, result: Any) -> None:
        colour = "1;32" if result.success else "1;31"
        self._print()
        self._print(self._c(colour, f"Run {result.status}: {result.summary()}"))

    # ---- totals & log file ---------------------------------------------------
    @property
    def input_tokens(self) -> int:
        return sum(s.input_tokens for s in self.steps)

    @property
    def output_tokens(self) -> int:
        return sum(s.output_tokens for s in self.steps)

    def save(self, directory: Path, result: Any) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        path = directory / f"run_{stamp}.json"
        payload = {
            "meta": self.meta,
            "result": {
                "status": result.status, "success": result.success,
                "files_written": result.files_written, "final_message": result.final_message,
            },
            "totals": {"steps": len(self.steps), "input_tokens": self.input_tokens,
                       "output_tokens": self.output_tokens,
                       "seconds": round(time.monotonic() - self.started, 2)},
            "steps": [asdict(s) for s in self.steps],
        }
        path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        return path
