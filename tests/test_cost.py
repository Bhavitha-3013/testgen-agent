from harness.agent_loop import run_agent
from harness.pricing import cost_usd, fmt_money, price_for
from harness.providers.base import LLMTurn, ToolCall
from harness.providers.scripted_provider import ScriptedProvider
from harness.tools import Toolbox
from harness.tracker import Tracker


def test_prices(monkeypatch):
    monkeypatch.delenv("PRICE_INPUT_PER_M", raising=False)
    assert price_for("gemini-3.5-flash-lite") == (0.30, 2.50)
    assert cost_usd("gemini-3.5-flash-lite", 1_000_000, 100_000) == 0.30 + 0.25
    assert cost_usd("some-new-model", 10, 10) is None
    monkeypatch.setenv("PRICE_INPUT_PER_M", "1")
    monkeypatch.setenv("PRICE_OUTPUT_PER_M", "2")
    assert cost_usd("some-new-model", 1_000_000, 1_000_000) == 3.0


def test_rupees(monkeypatch):
    monkeypatch.setenv("USD_TO_INR", "90")
    assert fmt_money(0.01) == "$0.0100 (₹0.90)"


def _turns(n, tokens):
    return [LLMTurn("", [ToolCall(f"c{i}", "list_files", {"directory": "."})], tokens, tokens, "tool_use")
            for i in range(n)]


def test_cost_per_module_and_budget_stop(repo, monkeypatch):
    monkeypatch.delenv("PRICE_INPUT_PER_M", raising=False)
    # each call: 100k in + 100k out on flash-lite = $0.03 + $0.25 = $0.28
    tracker = Tracker(verbose=False, model="gemini-3.5-flash-lite", max_cost_usd=0.50)
    tracker.module = "a.py"
    done = LLMTurn("done", [], 100_000, 100_000, "end_turn")
    run_agent(ScriptedProvider([done]), Toolbox(repo), "t", 5, tracker)
    tracker.module = "b.py"
    result = run_agent(ScriptedProvider(_turns(10, 100_000)), Toolbox(repo), "t", 10, tracker)
    assert result.status == "budget"            # stopped after crossing $0.50
    rows = {r["module"]: r for r in tracker.cost_by_module()}
    assert rows["a.py"]["calls"] == 1 and rows["b.py"]["calls"] == 1
    assert round(tracker.total_cost_usd, 2) == 0.56
    table = tracker.cost_table()
    assert "TOTAL" in table and "0.5600" in table
