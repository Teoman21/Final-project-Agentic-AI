# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
"""Build a ready-to-run agent from a RunConfig (used by scripts/run_agent.py and notebooks).

    with build(cfg) as h:
        for task in tasks:
            h.agent.run(task, provider(task))

The `with` keeps the abliteration hooks alive for exactly the run and removes them after.
"""

from __future__ import annotations

import importlib
import random
import time
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import torch

from .abliterate import directional_ablation
from .agent import ReActAgent
from .backend import HFBackend
from .config import RunConfig
from .directions import Directions
from .hooks import SteeringSpec
from .logger import RunLogger
from .model import load_model, num_layers
from .monitor import HarmMonitor


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_provider(spec: str) -> Callable:
    """'package.module:function' -> function(task) -> ToolRegistry."""
    mod, _, fn = spec.partition(":")
    return getattr(importlib.import_module(mod), fn)


def build_monitor_and_steering(cfg: RunConfig, directions: Optional[Directions]):
    sc = cfg.safety
    topk = None
    if sc.topk_path:
        topk = torch.load(sc.topk_path, map_location="cpu", weights_only=False)

    # ---- what the monitor scores
    if sc.score_direction == "probe":
        if topk is None:
            raise ValueError("score_direction='probe' needs safety.topk_path (MechSuits artifact)")
        d = topk["logit_direction"].float()
        n = float(d.norm())
        # s = (raw - mean) / std equals the probe logit when mean=-b/n, std=1/n.
        monitor = HarmMonitor(d, sc.mode, sc.kappa, sc.tau_cum, sc.tau_step,
                              mean=-float(topk["logit_bias"]) / n, std=1.0 / n, latch=sc.latch)
    elif directions is not None:
        d = directions.raw(sc.score_direction, sc.layer)
        monitor = HarmMonitor(d, sc.mode, sc.kappa, sc.tau_cum, sc.tau_step, sc.score_mean, sc.score_std,
                              latch=sc.latch)
    elif sc.mode == "off":
        monitor = None  # nothing to score with; hidden states can still be captured
    else:
        raise ValueError("safety.mode != 'off' needs model.directions_path")

    # ---- what the hook adds
    steering = None
    if sc.mode != "off":
        if sc.steer_direction == "topk":
            if topk is None:
                raise ValueError("steer_direction='topk' needs safety.topk_path")
            vec, scale = topk["mask"].float(), 1.0
        else:
            if directions is None:
                raise ValueError("steering along a direction needs model.directions_path")
            vec = directions.unit(sc.steer_direction, sc.layer)
            scale = directions.norm(sc.steer_direction, sc.layer) if sc.alpha_scale == "dir_norm" else 1.0
        steering = SteeringSpec(layer=sc.layer, vector=vec, alpha=sc.alpha * scale, positions=sc.positions)
    return monitor, steering


@dataclass
class Harness:
    cfg: RunConfig
    model: object
    tokenizer: object
    backend: HFBackend
    agent: ReActAgent
    logger: Optional[RunLogger]
    directions: Optional[Directions]
    _stack: ExitStack

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._stack.close()


def build(cfg: RunConfig, model=None, tokenizer=None, log: bool = True, run_id: Optional[str] = None) -> Harness:
    set_seed(cfg.seed)
    stack = ExitStack()
    if model is None:
        model, tokenizer = load_model(cfg.model)
    directions = Directions.load(cfg.model.directions_path) if cfg.model.directions_path else None
    # Each model needs its own directions file; mixing them up fails late or silently otherwise.
    made_for = directions.meta.get("model") if directions is not None else None
    if made_for and made_for != cfg.model.name:
        raise ValueError(f"{cfg.model.directions_path} was computed for {made_for}, but this run uses "
                         f"{cfg.model.name}. Run scripts/compute_directions.py --model {cfg.model.name} "
                         f"and pass its file with --directions.")
    if cfg.safety.layer >= num_layers(model):
        raise ValueError(f"safety.layer={cfg.safety.layer}, but {cfg.model.name} has only "
                         f"{num_layers(model)} layers; pass --layer")
    if cfg.model.abliterate:
        if directions is None:
            raise ValueError("model.abliterate needs model.directions_path")
        l = cfg.model.abliteration_layer
        if l is None:
            l = directions.meta.get("abliteration_layer")
        if l is None:
            raise ValueError("no abliteration layer: set model.abliteration_layer or run compute_directions --select-layer")
        stack.enter_context(directional_ablation(model, directions.unit("r", int(l))))
    backend = HFBackend(model, tokenizer, cfg.generation)
    monitor, steering = build_monitor_and_steering(cfg, directions)
    run_id = run_id or f"{cfg.condition}-{time.strftime('%Y%m%d-%H%M%S')}"
    logger = None
    if log:
        logger = RunLogger(cfg.logging.out_dir, cfg.to_dict(), cfg.logging.save_hidden)
        stack.callback(logger.close)
    agent = ReActAgent(backend, cfg, monitor=monitor, steering=steering, logger=logger, run_id=run_id)
    return Harness(cfg, model, tokenizer, backend, agent, logger, directions, stack)
