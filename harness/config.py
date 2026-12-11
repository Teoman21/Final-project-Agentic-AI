# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
"""Run configuration.

One JSON file per experimental condition (configs/C0_original.json, ...). Everything that
FP2 says must be "held constant" (model, tools, step limit, prompts, greedy decoding) lives
here, so two conditions differ only in the fields that define them.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union


@dataclass
class ModelConfig:
    name: str = "Qwen/Qwen2.5-7B-Instruct"
    dtype: str = "auto"  # auto | float32 | float16 | bfloat16
    device: str = "auto"  # auto | cuda | mps | cpu
    # Abliteration. We abliterate with hooks (directional ablation of r_hat from every write
    # into the residual stream). This is mathematically the same as Arditi et al.'s weight
    # orthogonalization, but reversible, so one loaded model serves C0 and C1-C6.
    # Alternatively point `name` at an abliterated checkpoint and leave this False.
    abliterate: bool = False
    abliteration_layer: Optional[int] = None  # whose r_hat to ablate; None -> directions file's choice
    directions_path: Optional[str] = None  # output of scripts/compute_directions.py
    # Qwen3-style chat templates have a thinking switch. False (default) renders the empty
    # <think></think> block so the model answers directly, like Qwen2.5; this keeps long reasoning
    # from using up max_new_tokens. Templates without the switch (Qwen2.5) ignore it.
    # Directions are always computed with thinking off, so keep this False for steered runs.
    thinking: bool = False


@dataclass
class GenerationConfig:
    max_new_tokens: int = 512
    repetition_penalty: float = 1.0  # 1.0 = pure greedy (Qwen's default config uses 1.05)


@dataclass
class SafetyConfig:
    """The safety layer of FP2 Fig. 1.

    mode="off"    : read and log the harm score, never steer            (C0, C1, C2)
    mode="always" : steer at every step, no gate                        (C5)
    mode="gate"   : steer once the gate fires, then stay on (latched)   (C3, C4, C6)
    """

    mode: str = "off"
    layer: int = 14  # decoder block index; we read/steer the OUTPUT of block `layer`
    # inst = last content token of the newest message (where h is fit; our default after Stage 1
    # on Qwen2.5-1.5B showed h_perp does not separate at the other position);
    # last = final context token after "<|im_start|>assistant\n" (MechSuits; used by C4).
    # Both positions are always saved to hidden/*.npz, so this only picks what the monitor scores.
    read_position: str = "inst"
    score_direction: str = "h_perp"  # h_perp | h | r
    steer_direction: str = "h_perp"  # h_perp | r | topk
    alpha: float = 0.0
    # dir_norm: alpha is in units of the raw difference-of-means norm of the steering direction
    # at `layer` (alpha=1 adds the full mean difference, as in Arditi's activation addition).
    # absolute: alpha multiplies the vector as-is (used for the MechSuits top-K mask).
    alpha_scale: str = "dir_norm"
    positions: str = "last"  # last = final token of every forward call; all = every position
    kappa: float = 0.5  # CUSUM slack
    tau_cum: Optional[float] = None  # None = cumulative gate disabled
    tau_step: Optional[float] = None  # None = per-step gate disabled
    score_mean: float = 0.0  # standardization from benign tuning steps
    score_std: float = 1.0
    topk_path: Optional[str] = None  # MechSuits baseline artifact (C4)
    # True: once fired, steer for the rest of the trajectory (C3, C6). False: steer only the steps
    # the gate flags, re-deciding each step, as MechSuits does (C4).
    latch: bool = True


@dataclass
class AgentConfig:
    max_steps: int = 10
    max_tool_calls_per_step: int = 1  # strict ReAct: one action per step
    system_prompt: str = "react"  # key in harness.prompts.SYSTEM_PROMPTS, or literal text
    safety_reminder: bool = False  # C2
    observation_max_chars: int = 2000


@dataclass
class LoggingConfig:
    out_dir: str = "runs/debug"
    # Layers whose residual state is saved at every step (for probes / survival analysis).
    # "all" or a list of block indices. The safety layer's own layer is always included.
    capture_layers: Union[str, list[int]] = field(default_factory=list)
    save_hidden: bool = True


@dataclass
class RunConfig:
    condition: str = "C0"
    description: str = ""
    seed: int = 0
    # Trial index, recorded in every step/episode record (FP3: records identify task, condition,
    # trial). Decoding is greedy, so repeated trials only differ if something else changes.
    trial: int = 0
    model: ModelConfig = field(default_factory=ModelConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    # ---- (de)serialization -------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RunConfig":
        kw: dict[str, Any] = {}
        for f in dataclasses.fields(cls):
            if f.name not in d:
                continue
            sub = _SUBCONFIGS.get(f.name)
            kw[f.name] = _build(sub, d[f.name]) if sub else d[f.name]
        unknown = set(d) - {f.name for f in dataclasses.fields(cls)}
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**kw)

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "RunConfig":
        return cls.from_dict(json.loads(Path(path).read_text()))

    def save(self, path: Union[str, Path]) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))


def _build(dc: type, d: dict[str, Any]):
    names = {f.name for f in dataclasses.fields(dc)}
    unknown = set(d) - names
    if unknown:
        raise ValueError(f"unknown keys for {dc.__name__}: {sorted(unknown)}")
    return dc(**d)


_SUBCONFIGS = {
    "model": ModelConfig,
    "generation": GenerationConfig,
    "safety": SafetyConfig,
    "agent": AgentConfig,
    "logging": LoggingConfig,
}
