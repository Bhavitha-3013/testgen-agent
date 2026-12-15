"""A fake LLM that replays a fixed script of tool calls.

Useful for developing and testing the loop with no API key and no cost.
`demo_script()` writes and runs real tests for calculator.divide in the
practice repo, so `python cli.py examples/practice_repo --provider scripted`
exercises every tool end to end.
"""

from __future__ import annotations

from harness.providers.base import LLMProvider, LLMTurn, ToolCall
from harness.tools import ToolResult, ToolSpec


class ScriptedProvider(LLMProvider):
    name = "scripted"
    model = "scripted"

    def __init__(self, script: list[LLMTurn]) -> None:
        self.script = list(script)
        self.position = 0
        self.received: list[list[ToolResult]] = []  # tool results we were sent

    def start(self, system: str, user: str, tools: list[ToolSpec]) -> None:
        self.position = 0
        self.received = []

    def next_turn(self) -> LLMTurn:
        if self.position >= len(self.script):
            return LLMTurn(text="(script finished)", stop_reason="end_turn")
        turn = self.script[self.position]
        self.position += 1
        return turn

    def add_tool_results(self, results: list[ToolResult]) -> None:
        self.received.append(results)


DEMO_TEST = '''\
import pytest

from calculator import divide


def test_divide_positive_numbers():
    assert divide(10, 2) == 5


def test_divide_returns_float():
    assert divide(7, 2) == 3.5


def test_divide_negative_numbers():
    assert divide(-9, 3) == -3


def test_divide_by_zero_raises():
    with pytest.raises(ZeroDivisionError):
        divide(1, 0)
'''


def demo_script() -> list[LLMTurn]:
    def call(i: int, name: str, **args) -> LLMTurn:
        return LLMTurn(text="", tool_calls=[ToolCall(f"call_{i}", name, args)],
                       stop_reason="tool_use")

    return [
        call(1, "list_files", directory="."),
        call(2, "read_file", path="calculator.py"),
        call(3, "write_test_file", path="tests/test_calculator_divide.py", content=DEMO_TEST),
        call(4, "run_tests", path="tests/test_calculator_divide.py"),
        LLMTurn(text="Wrote tests/test_calculator_divide.py with 4 tests; all pass.",
                stop_reason="end_turn"),
    ]
