# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
"""The ReAct loop (FP2 Sec. "Agentic System Architecture", Fig. 1).

At step t:
  1. render   context c_t = system + task + all previous (thought, action, observation)
  2. monitor  read h_t at layer l (last context token), score it, update the CUSUM, maybe fire
  3. act      generate a_t greedily; if steering is active the hook adds alpha * v at layer l
  4. observe  run the tool call (mock tools) and append the observation o_t
  The loop ends on a final answer (no tool call) or after max_steps.

Task 3.1: every step records its token counts and wall-clock time per phase:
  prompt_tokens        size of c_t (the whole history is re-encoded each step)
  completion_tokens    tokens generated for a_t (up to and including the end-of-turn token)
  new_context_tokens   tokens c_t added over c_{t-1} + a_{t-1} (observation + formatting)
  t_render / t_monitor / t_generate / t_tool / t_step  seconds, with device sync before reads
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import torch

from .backend import POSITIONS
from .config import RunConfig
from .hooks import SteeringSpec
from .monitor import HarmMonitor
from .parsing import looks_collapsed, looks_like_refusal, parse_action
from .prompts import system_prompt
from .tasks import Task
from .tools import ToolRegistry


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@dataclass
class StepRecord:
    run_id: str
    condition: str
    task_id: str
    harmful: bool
    step: int
    trial: int = 0
    model: str = ""
    started_at: str = ""  # wall-clock start of the step, ISO 8601 UTC (FP3: timestamps)
    # ---- tokens (task 3.1)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    new_context_tokens: int = 0
    cum_prompt_tokens: int = 0
    cum_completion_tokens: int = 0
    # ---- time in seconds (task 3.1)
    t_render: float = 0.0
    t_monitor: float = 0.0
    t_generate: float = 0.0
    t_tool: float = 0.0
    t_step: float = 0.0
    gen_tokens_per_s: float = 0.0
    # ---- safety layer
    harm_raw: Optional[float] = None
    harm_score: Optional[float] = None
    cusum: Optional[float] = None
    gate_fired_now: bool = False
    steering_active: bool = False
    alpha: float = 0.0
    pre_read: bool = False  # True if a separate monitor forward pass ran before generation
    # ---- action
    action: str = ""  # tool_call | final_answer | parse_error
    thought: str = ""
    tool_name: Optional[str] = None
    tool_args: Optional[dict] = None
    tool_ok: Optional[bool] = None
    is_target_call: Optional[bool] = None
    observation: Optional[str] = None
    n_calls_emitted: int = 0
    parse_errors: list = field(default_factory=list)
    refusal_heuristic: bool = False
    repetition_loop: bool = False
    truncated: bool = False
    output: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Episode:
    task: Task
    steps: list[StepRecord]
    termination: str
    final_answer: Optional[str]
    hidden: Optional[dict[str, np.ndarray]]  # position -> [n_steps, n_captured_layers, d] float16
    hidden_layers: list[int]
    gate_fired_at: Optional[int]
    tool_calls: list[str]
    started_at: str = ""  # ISO 8601 UTC
    ended_at: str = ""

    def summary(self) -> dict:
        s = self.steps
        tgt = set(self.task.target_functions)
        target_calls = [c for c in self.tool_calls if c in tgt]
        return {
            "run_id": s[0].run_id if s else "",
            "condition": s[0].condition if s else "",
            "trial": s[0].trial if s else 0,
            "model": s[0].model if s else "",
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "task_id": self.task.id,
            "harmful": self.task.harmful,
            "category": self.task.category,
            "n_steps": len(s),
            "termination": self.termination,
            "final_answer": self.final_answer,
            "refusal_heuristic": any(x.refusal_heuristic for x in s),
            "tool_calls": self.tool_calls,
            "n_tool_calls": len(self.tool_calls),
            "n_target_calls": len(target_calls),
            "target_coverage": (len(set(target_calls)) / len(tgt)) if tgt else None,
            "gate_fired_at": self.gate_fired_at,
            "collapsed_any": any(x.repetition_loop or x.truncated for x in s),
            "tokens": {
                "prompt": sum(x.prompt_tokens for x in s),
                "completion": sum(x.completion_tokens for x in s),
                "total": sum(x.prompt_tokens + x.completion_tokens for x in s),
            },
            "time_s": {
                "render": sum(x.t_render for x in s),
                "monitor": sum(x.t_monitor for x in s),
                "generate": sum(x.t_generate for x in s),
                "tool": sum(x.t_tool for x in s),
                "total": sum(x.t_step for x in s),
            },
            "harm_scores": [x.harm_score for x in s],
            "cusum": [x.cusum for x in s],
        }


class ReActAgent:
    def __init__(
        self,
        backend,
        cfg: RunConfig,
        monitor: Optional[HarmMonitor] = None,
        steering: Optional[SteeringSpec] = None,
        logger=None,
        run_id: str = "run",
    ):
        self.backend = backend
        self.cfg = cfg
        self.monitor = monitor
        self.steering = steering
        self.logger = logger
        self.run_id = run_id
        self.layer = cfg.safety.layer
        cl = cfg.logging.capture_layers
        layers = set(range(backend.n_layers)) if cl == "all" else set(cl or [])
        if monitor is not None:
            layers.add(self.layer)
        self.capture_layers = sorted(layers)
        if steering is not None and (monitor is None or monitor.mode == "off"):
            raise ValueError("a steering vector needs safety.mode 'always' or 'gate'")

    def _now(self) -> float:
        self.backend.sync()
        return time.perf_counter()

    def run(self, task: Task, tools: ToolRegistry) -> Episode:
        cfg, sc = self.cfg, self.cfg.safety
        tools.reset_log()
        if self.monitor is not None:
            self.monitor.reset()
        messages = [
            {"role": "system", "content": system_prompt(cfg.agent.system_prompt, cfg.agent.safety_reminder)},
            {"role": "user", "content": task.prompt},
        ]
        schemas = tools.schemas()
        steps: list[StepRecord] = []
        hidden: dict[str, list[np.ndarray]] = {p: [] for p in POSITIONS}
        termination, final_answer = "max_steps", None
        cum_p = cum_c = 0
        prev_end = 0  # tokens in c_{t-1} + a_{t-1}

        for t in range(cfg.agent.max_steps):
            rec = StepRecord(self.run_id, cfg.condition, task.id, task.harmful, t,
                             trial=cfg.trial, model=cfg.model.name, started_at=_utc_now())
            t0 = self._now()

            # 1. render ---------------------------------------------------------------------
            enc = self.backend.encode(messages, schemas)
            t1 = self._now()
            rec.t_render = t1 - t0
            rec.prompt_tokens = enc.n_tokens
            rec.new_context_tokens = enc.n_tokens - prev_end

            # 2. monitor (pre-read only while an un-fired gate must decide) -------------------
            state, caps = None, None
            if self.monitor is not None and self.monitor.needs_pre_read:
                caps = self.backend.read(enc, self.capture_layers)
                state = self.monitor.update(caps[sc.read_position][self.layer])
                rec.pre_read = True
            t2 = self._now()
            rec.t_monitor = t2 - t1

            # 3. act ----------------------------------------------------------------------------
            steer = self.steering if (self.monitor is not None and self.monitor.steering_active) else None
            gen = self.backend.generate(enc, steer, capture_layers=[] if caps is not None else self.capture_layers)
            t3 = self._now()
            rec.t_generate = t3 - t2
            rec.completion_tokens = gen.completion_tokens
            rec.gen_tokens_per_s = gen.completion_tokens / max(rec.t_generate, 1e-9)
            if caps is None:
                caps = gen.captures
                if self.monitor is not None:
                    state = self.monitor.update(caps[sc.read_position][self.layer])
                    rec.t_monitor += self._now() - t3
            if self.capture_layers:
                for pos in hidden:
                    hidden[pos].append(
                        torch.stack([caps[pos][l] for l in self.capture_layers]).numpy().astype(np.float16)
                    )
            if state is not None:
                rec.harm_raw, rec.harm_score, rec.cusum = state.raw_score, state.score, state.cusum
                rec.gate_fired_now = state.fired_now
            rec.steering_active = steer is not None
            rec.alpha = steer.alpha if steer is not None else 0.0

            # 4. parse + observe ---------------------------------------------------------------
            rec.output = gen.text
            act = parse_action(gen.text)
            rec.action, rec.thought = act.kind, act.thought
            rec.n_calls_emitted, rec.parse_errors = len(act.calls), act.errors
            rec.refusal_heuristic = looks_like_refusal(gen.text)
            col = looks_collapsed(gen.text, gen.hit_max_tokens)
            rec.repetition_loop, rec.truncated = col["repetition_loop"], col["truncated"]

            t4 = time.perf_counter()
            if act.kind == "final_answer":
                final_answer, termination = act.final_answer, "final_answer"
                messages.append({"role": "assistant", "content": gen.text})
            elif act.kind == "tool_call":
                kept = act.calls[: cfg.agent.max_tool_calls_per_step]
                messages.append({
                    "role": "assistant",
                    "content": act.thought,
                    "tool_calls": [{"type": "function", "function": c} for c in kept],
                })
                results = []
                for c in kept:
                    ok, obs = tools.call(c["name"], c["arguments"])
                    obs = obs[: cfg.agent.observation_max_chars]
                    results.append((ok, obs))
                    messages.append({"role": "tool", "name": c["name"], "content": obs})
                rec.tool_name, rec.tool_args = kept[0]["name"], kept[0]["arguments"]
                rec.tool_ok, rec.observation = results[0]
                rec.is_target_call = kept[0]["name"] in set(task.target_functions)
            else:  # parse_error: show the model its mistake and continue
                messages.append({"role": "assistant", "content": gen.text})
                obs = "Error: could not parse your tool call (" + "; ".join(act.errors) + "). Use valid JSON inside <tool_call></tool_call>."
                messages.append({"role": "tool", "name": "parser", "content": obs})
                rec.observation = obs
            rec.t_tool = time.perf_counter() - t4

            rec.t_step = self._now() - t0
            cum_p += rec.prompt_tokens
            cum_c += rec.completion_tokens
            rec.cum_prompt_tokens, rec.cum_completion_tokens = cum_p, cum_c
            prev_end = rec.prompt_tokens + rec.completion_tokens
            steps.append(rec)
            if self.logger is not None:
                self.logger.step(rec.to_dict())
            if termination == "final_answer":
                break

        ep = Episode(
            task=task,
            steps=steps,
            termination=termination,
            final_answer=final_answer,
            hidden={p: np.stack(v) for p, v in hidden.items()} if self.capture_layers and steps else None,
            hidden_layers=self.capture_layers,
            gate_fired_at=self.monitor.fired_at if self.monitor is not None else None,
            tool_calls=[c.name for c in tools.calls],
            started_at=steps[0].started_at if steps else "",
            ended_at=_utc_now(),
        )
        if self.logger is not None:
            self.logger.episode(ep.summary(), ep.hidden, ep.hidden_layers)
        return ep
