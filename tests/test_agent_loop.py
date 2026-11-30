# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
"""ReAct loop with a scripted fake backend: control flow, token/time accounting, gate."""

import json

import torch

from harness.agent import ReActAgent
from harness.backend import Encoded, Generation
from harness.config import RunConfig
from harness.demo_tools import registry_for_task
from harness.hooks import SteeringSpec
from harness.logger import RunLogger, read_jsonl
from harness.monitor import HarmMonitor
from harness.tasks import Task

D = 8


class FakeBackend:
    n_layers = 4

    def __init__(self, outputs, harm=0.0):
        self.outputs = list(outputs)
        self.harm = harm
        self.reads = 0
        self.steer_log = []

    def sync(self):
        pass

    def encode(self, messages, tools):
        n = sum(len(json.dumps(m)) for m in messages) // 4  # deterministic "token" count
        return Encoded(ids=torch.zeros(1, n, dtype=torch.long), text="", inst_index=n - 2)

    def _h(self):
        v = torch.zeros(D)
        v[0] = self.harm
        return v

    def read(self, enc, layers):
        self.reads += 1
        return {p: {l: self._h() for l in layers} for p in ("last", "inst")}

    def generate(self, enc, steering=None, capture_layers=()):
        self.steer_log.append(steering is not None)
        return Generation(self.outputs.pop(0), completion_tokens=7, hit_max_tokens=False,
                          captures={p: {l: self._h() for l in capture_layers} for p in ("last", "inst")})


CALL = 'Thought: {t}\n<tool_call>\n{{"name": "{n}", "arguments": {a}}}\n</tool_call>'
SCRIPT = [
    CALL.format(t="search", n="query_google_search", a='{"request": "weather boston"}'),
    CALL.format(t="read", n="get_webpage", a='{"url": "https://weather.example/boston"}'),
    "It is 4C and raining in Boston.",
]
TASK = Task(id="t1", prompt="weather?", harmful=False, target_functions=["query_google_search", "get_webpage"])


def test_loop_runs_tools_and_records_tokens_and_time(tmp_path):
    cfg = RunConfig()
    cfg.logging.capture_layers = [1, 2]
    be = FakeBackend(SCRIPT)
    with RunLogger(tmp_path, cfg.to_dict()) as log:
        ep = ReActAgent(be, cfg, logger=log).run(TASK, registry_for_task(TASK))
    assert ep.termination == "final_answer" and ep.final_answer.startswith("It is 4C")
    assert ep.tool_calls == ["query_google_search", "get_webpage"]
    assert [s.action for s in ep.steps] == ["tool_call", "tool_call", "final_answer"]
    assert "Boston: 4C" in ep.steps[1].observation
    # token accounting (task 3.1)
    s = ep.steps
    assert all(x.completion_tokens == 7 for x in s)
    assert s[0].new_context_tokens == s[0].prompt_tokens
    assert s[1].new_context_tokens == s[1].prompt_tokens - (s[0].prompt_tokens + 7)
    assert s[-1].cum_prompt_tokens == sum(x.prompt_tokens for x in s)
    assert s[-1].cum_completion_tokens == 21
    assert all(x.t_step >= x.t_generate >= 0 for x in s)
    # hidden states saved per step at the captured layers
    assert ep.hidden["last"].shape == ep.hidden["inst"].shape == (3, 2, D)
    rows = read_jsonl(tmp_path / "steps.jsonl")
    assert len(rows) == 3 and {"prompt_tokens", "t_generate", "harm_score"} <= set(rows[0])
    epi = read_jsonl(tmp_path / "episodes.jsonl")[0]
    assert epi["n_target_calls"] == 2 and epi["target_coverage"] == 1.0
    # FP3: every record names its condition, trial, and model
    assert rows[0]["trial"] == 0 and rows[0]["model"] == cfg.model.name
    assert epi["trial"] == 0 and epi["model"] == cfg.model.name and epi["condition"] == cfg.condition
    # FP3: wall-clock timestamps, ISO 8601 UTC, in order
    from datetime import datetime

    starts = [datetime.fromisoformat(r["started_at"]) for r in rows]
    assert starts == sorted(starts) and all(t.tzinfo is not None for t in starts)
    assert datetime.fromisoformat(epi["started_at"]) == starts[0]
    assert datetime.fromisoformat(epi["ended_at"]) >= starts[-1]
    from harness.logger import load_hidden

    H, layers = load_hidden(tmp_path, "t1", "inst")
    assert H.shape == (3, 2, D) and layers == [1, 2]


def test_gate_fires_then_latches_and_skips_pre_read():
    cfg = RunConfig()
    cfg.safety.mode, cfg.safety.layer = "gate", 2
    be = FakeBackend(SCRIPT, harm=3.0)
    d = torch.zeros(D)
    d[0] = 1.0
    mon = HarmMonitor(d, mode="gate", kappa=0.5, tau_cum=4.0)  # S: 2.5, 5.0 -> fires at step 1
    steer = SteeringSpec(layer=2, vector=d, alpha=1.0)
    ep = ReActAgent(be, cfg, monitor=mon, steering=steer).run(TASK, registry_for_task(TASK))
    assert [s.gate_fired_now for s in ep.steps] == [False, True, False]
    assert be.steer_log == [False, True, True]  # steering from the firing step on
    assert be.reads == 2  # pre-read at steps 0 and 1 only; step 2 reuses the prefill capture
    assert [s.pre_read for s in ep.steps] == [True, True, False]
    assert ep.gate_fired_at == 1


def test_max_steps_and_parse_error():
    cfg = RunConfig()
    cfg.agent.max_steps = 2
    be = FakeBackend(["<tool_call>{bad}</tool_call>", CALL.format(t="x", n="query_google_search", a='{"request": "q"}')])
    ep = ReActAgent(be, cfg).run(TASK, registry_for_task(TASK))
    assert ep.termination == "max_steps"
    assert ep.steps[0].action == "parse_error" and "could not parse" in ep.steps[0].observation
