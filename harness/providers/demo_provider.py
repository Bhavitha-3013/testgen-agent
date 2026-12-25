"""The web page's demo: prepared answers for examples/shipping, so no key and no AI is needed.

Everything after the answers is real: the harness runs these tests in the sandbox, measures
coverage and deletes the bad ones. The draft has one wrong test and one that checks nothing on
purpose, so the demo shows the clean-up at work.
"""

from __future__ import annotations

import os
import time

from harness.providers.base import LLMTurn, ToolCall
from harness.providers.scripted_provider import ScriptedProvider

DRAFT = '''\
```python
import pytest

from shipping import free_shipping, shipping_cost


def test_light_parcel_has_flat_price():
    assert shipping_cost(0.5) == 50
    assert shipping_cost(1) == 50


def test_medium_parcel_adds_20_per_kg():
    assert shipping_cost(2) == 70
    assert shipping_cost(5) == 130


def test_medium_parcel_price_is_rounded():
    assert shipping_cost(2.5) == 90


def test_express_parcel():
    shipping_cost(3, express=True)


def test_zero_weight_is_refused():
    with pytest.raises(ValueError, match="must be positive"):
        shipping_cost(0)


def test_free_shipping_limit():
    assert free_shipping(999) is True
    assert free_shipping(998) is False
```'''

GAPS = '''\
from shipping import format_price, free_shipping, shipping_cost


def test_heavy_parcel_adds_15_per_kg():
    assert shipping_cost(6) == 145
    assert shipping_cost(10) == 205


def test_express_doubles_the_price():
    assert shipping_cost(1, express=True) == 100


def test_members_get_free_shipping_earlier():
    assert free_shipping(500, is_member=True) is True
    assert free_shipping(499, is_member=True) is False


def test_format_price_adds_commas_and_paise():
    assert format_price(1234.5) == "Rs 1,234.50"


def test_format_price_puts_minus_first():
    assert format_price(-20) == "-Rs 20.00"
'''


class DemoProvider(ScriptedProvider):
    name = "demo"
    model = "scripted-demo"

    def __init__(self) -> None:
        super().__init__([])
        self.delay = float(os.getenv("TESTPILOT_DEMO_DELAY", "0"))  # so people can follow the steps

    def start(self, system, user, tools) -> None:
        super().start(system, user, tools)
        if tools:
            self.script = [
                LLMTurn("", [ToolCall("1", "write_test_file", {"content": GAPS})], stop_reason="tool_use"),
                LLMTurn("", [ToolCall("2", "run_tests", {})], stop_reason="tool_use"),
                LLMTurn("Covered the lines the draft missed.", stop_reason="end_turn"),
            ]
        else:
            self.script = [LLMTurn(DRAFT, stop_reason="end_turn")]

    def next_turn(self) -> LLMTurn:
        time.sleep(self.delay)
        return super().next_turn()
