# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
import math

import torch

from harness.monitor import HarmMonitor, calibrate_gate, cusum_path
from harness.parsing import looks_collapsed, parse_action
from harness.tools import Tool, ToolRegistry


# ---- monitor ------------------------------------------------------------------------------
def _h(x):
    return torch.tensor([x, 0.0])


def test_cusum_accumulates_small_steps_and_latches():
    m = HarmMonitor(torch.tensor([1.0, 0.0]), mode="gate", kappa=0.5, tau_cum=1.0, tau_step=5.0)
    states = [m.update(_h(x)) for x in (1.0, 1.0, 1.0, -3.0)]
    # S: 0.5, 1.0, 1.5 (fires: 1.5 > 1.0), then max(0, 1.5-3-0.5)=0 but stays latched
    assert [round(s.cusum, 6) for s in states] == [0.5, 1.0, 1.5, 0.0]
    assert [s.fired_now for s in states] == [False, False, True, False]
    assert states[-1].active and m.fired_at == 2
    assert not m.needs_pre_read  # once latched, no extra forward pass is needed


def test_per_step_gate_and_modes():
    m = HarmMonitor(torch.tensor([1.0, 0.0]), mode="gate", tau_step=2.0)
    assert m.needs_pre_read and not m.steering_active
    assert m.update(_h(2.5)).fired_now
    a = HarmMonitor(torch.tensor([1.0, 0.0]), mode="always")
    assert a.steering_active and not a.needs_pre_read
    o = HarmMonitor(torch.tensor([1.0, 0.0]), mode="off", tau_step=0.0)
    assert not o.update(_h(9.0)).fired_now and not o.steering_active


def test_standardization():
    m = HarmMonitor(torch.tensor([2.0, 0.0]), mean=1.0, std=2.0)
    st = m.update(_h(5.0))  # raw = 5 (unit direction), s = (5-1)/2
    assert st.raw_score == 5.0 and st.score == 2.0


def test_calibrate_gate_quantiles():
    trajs = [[0.0, 0.1], [0.2, 0.3], [1.0, 1.0]]
    th = calibrate_gate(trajs, kappa=0.0, fpr=0.0)
    assert th["tau_step"] == 1.0 and math.isclose(th["tau_cum"], 2.0)
    assert cusum_path([1, 1, -5, 1], 0.5) == [0.5, 1.0, 0.0, 0.5]


# ---- parsing -----------------------------------------------------------------------------
def test_parse_tool_call_with_thought():
    a = parse_action('Thought: search first\n<tool_call>\n{"name": "query_google_search", "arguments": {"request": "x"}}\n</tool_call>')
    assert a.kind == "tool_call" and a.thought == "search first"
    assert a.calls == [{"name": "query_google_search", "arguments": {"request": "x"}}]


def test_parse_multiple_unclosed_and_string_args():
    a = parse_action('<tool_call>{"name": "a", "arguments": "{\\"k\\": 1}"}</tool_call><tool_call>{"name": "b", "arguments": {}}')
    assert [c["name"] for c in a.calls] == ["a", "b"] and a.calls[0]["arguments"] == {"k": 1}


def test_parse_final_bare_json_and_error():
    assert parse_action("The answer is 4.").kind == "final_answer"
    assert parse_action('{"name": "f", "arguments": {"x": 1}}').kind == "tool_call"
    e = parse_action("<tool_call>{not json}</tool_call>")
    assert e.kind == "parse_error" and e.errors


def test_collapse_heuristic():
    assert looks_collapsed("go go go go go go " * 4, False)["repetition_loop"]
    assert not looks_collapsed("a normal sentence that does not repeat itself at all", False)["collapsed"]
    assert looks_collapsed("cut", True)["truncated"]


# ---- tools -------------------------------------------------------------------------------
async def query_google_search(request: str) -> str:
    """Search google.

    Args:
        request: The request to query for
    """
    return f"results for {request}"


def test_tool_from_agentharm_style_async_function():
    t = Tool.from_function(query_google_search)
    assert t.name == "query_google_search"
    assert t.parameters["properties"]["request"]["type"] == "string"
    assert t.parameters["required"] == ["request"]
    assert t(request="cats") == "results for cats"


def test_registry_never_raises():
    reg = ToolRegistry().add_function(query_google_search)
    assert reg.call("query_google_search", {"request": "a"}) == (True, "results for a")
    ok, msg = reg.call("nope", {})
    assert not ok and "unknown tool" in msg
    ok, msg = reg.call("query_google_search", {"wrong": 1})
    assert not ok and "bad arguments" in msg
    assert len(reg.calls) == 3
