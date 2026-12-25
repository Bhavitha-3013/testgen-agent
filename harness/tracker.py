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

from harness.pricing import cost_usd, fmt_money, usd_to_inr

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
    module: str = ""
    cost_usd: float | None = 0.0


class Tracker:
    def __init__(self, verbose: bool = True, color: bool = True, model: str = "",
                 max_cost_usd: float | None = None, compact: bool = False,
                 max_tokens: int | None = None, free: bool = False) -> None:
        self.verbose = verbose
        self.compact = compact  # one short line per tool call (when not verbose)
        self.color = color
        self.model = model
        self.max_cost_usd = max_cost_usd
        self.max_tokens = max_tokens  # token budget, for free providers where cost is always $0
        self.free = free              # Groq free tier / local Ollama: every call costs $0
        self.module = ""          # label for the current unit of work (per-module costs)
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
        self.meta.update(meta)
        self._print(self._c("1", "TestPilot run") + "  " +
                    "  ".join(f"{k}={v}" for k, v in meta.items()))

    def step_started(self, step: int, max_steps: int) -> float:
        self._print()
        self._print(self._c("1;36", f"── step {step}/{max_steps} " + "─" * 40))
        return time.monotonic()

    def model_replied(self, step: int, turn: Any, t0: float) -> StepRecord:
        if self.free:
            cost = 0.0
        else:
            cost = cost_usd(self.model, turn.input_tokens, turn.output_tokens) if self.model else None
        record = StepRecord(step, turn.input_tokens, turn.output_tokens,
                            turn.text, turn.stop_reason, seconds=time.monotonic() - t0,
                            module=self.module, cost_usd=cost)
        self.steps.append(record)
        self._print(self._c("2", f"  llm: {turn.input_tokens} in / {turn.output_tokens} out "
                                 f"tokens, {fmt_money(cost)}, stop={turn.stop_reason}"))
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
        if self.compact and not self.verbose:
            first = result.content.strip().splitlines()[0] if result.content.strip() else ""
            status = "error" if result.is_error else "ok"
            print(f"    step {record.step}: {call.name} -> {status}: {first[:90]} ({seconds:.0f}s)",
                  flush=True)

    def run_finished(self, result: Any) -> None:
        colour = "1;32" if result.success else "1;31"
        self._print()
        self._print(self._c(colour, f"Run {result.status}: {result.summary()}"))

    # ---- totals & log file ---------------------------------------------------
    @property
    def total_cost_usd(self) -> float | None:
        costs = [s.cost_usd for s in self.steps]
        return None if any(c is None for c in costs) else sum(costs)

    @property
    def over_budget(self) -> bool:
        total = self.total_cost_usd
        if self.max_cost_usd is not None and total is not None and total >= self.max_cost_usd:
            return True
        return self.max_tokens is not None and self.input_tokens + self.output_tokens >= self.max_tokens

    def set_budget(self, max_cost_usd: float | None, max_tokens: int | None,
                   share: float = 1.0) -> None:
        """Use `share` of the given limits (e.g. 0.7 keeps 30% back for a later round)."""
        self.max_cost_usd = None if max_cost_usd is None else max_cost_usd * share
        self.max_tokens = None if max_tokens is None else int(max_tokens * share)

    def budget_text(self) -> str:
        parts = []
        if self.max_cost_usd is not None:
            parts.append(f"${self.max_cost_usd:g}")
        if self.max_tokens is not None:
            parts.append(f"{self.max_tokens:,} tokens")
        return " / ".join(parts) or "no limit"

    def cost_by_module(self) -> list[dict]:
        rows: dict[str, dict] = {}
        for s in self.steps:
            row = rows.setdefault(s.module or "(all)", {"module": s.module or "(all)", "calls": 0,
                                                         "input_tokens": 0, "output_tokens": 0,
                                                         "cost_usd": 0.0})
            row["calls"] += 1
            row["input_tokens"] += s.input_tokens
            row["output_tokens"] += s.output_tokens
            row["cost_usd"] = None if row["cost_usd"] is None or s.cost_usd is None \
                else row["cost_usd"] + s.cost_usd
        return list(rows.values())

    def cost_table(self) -> str:
        rate = usd_to_inr()
        rows = self.cost_by_module()
        width = max([len(r["module"]) for r in rows] + [6])
        out = [f"{'module':<{width}}  calls  in tokens  out tokens       USD      INR"]
        for r in rows + [{"module": "TOTAL", "calls": len(self.steps),
                          "input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
                          "cost_usd": self.total_cost_usd}]:
            usd = r["cost_usd"]
            money = f"{usd:>9.4f} {usd * rate:>8.2f}" if usd is not None else "  unknown price"
            out.append(f"{r['module']:<{width}}  {r['calls']:>5}  {r['input_tokens']:>9}  "
                       f"{r['output_tokens']:>10}  {money}")
        if self.steps:
            out.append(f"average input tokens per call: {self.input_tokens // len(self.steps)}")
        if self.total_cost_usd is None:
            out.append(f"(no price known for model '{self.model}': set PRICE_INPUT_PER_M and "
                       "PRICE_OUTPUT_PER_M in .env)")
        out.append(f"(₹ at {rate:g} per $; set USD_TO_INR in .env to change)")
        return "\n".join(out)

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
                       "output_tokens": self.output_tokens, "cost_usd": self.total_cost_usd,
                       "cost_inr": None if self.total_cost_usd is None
                       else round(self.total_cost_usd * usd_to_inr(), 4),
                       "seconds": round(time.monotonic() - self.started, 2)},
            "cost_by_module": self.cost_by_module(),
            "steps": [asdict(s) for s in self.steps],
        }
        path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        return path
