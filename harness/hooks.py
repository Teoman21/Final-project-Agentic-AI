# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
"""PyTorch forward hooks on decoder blocks: read, steer, stop early.

Convention: "layer l" means the OUTPUT of decoder block l (0-based), i.e. the residual
stream after block l has added its attention and MLP outputs. In Hugging Face terms that is
`output_hidden_states[l + 1]` (except for the last block, where HF applies the final norm).

One hook per block does three things, in this order:
  1. capture: on the first forward call (the prefill), store the residual vector at
     `capture_index` (default: last position). Captured BEFORE steering is added, so the
     harm score is never contaminated by our own push at the same layer.
  2. steer: add alpha * v to the residual stream (every position, or only the final one).
     During `generate` with a KV cache, the "final position" of each decoding call is the
     token being generated, so positions="last" steers every generated token.
  3. stop: if this is `stop_after`, raise StopForward. A monitor read only needs layers up
     to l, so we skip the rest of the network (costs ~l/L of a prefill instead of 1).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Iterable, Iterator, Optional, Union

import torch
from torch import nn

from .model import decoder_layers


class StopForward(Exception):
    """Raised inside a hook to abort the forward pass once the needed layers are read."""


@dataclass
class SteeringSpec:
    layer: int
    vector: torch.Tensor  # [d]; unit direction, or a 0/1 mask for the MechSuits baseline
    alpha: float
    positions: str = "last"  # last | all

    def delta(self, like: torch.Tensor) -> torch.Tensor:
        return (self.alpha * self.vector).to(device=like.device, dtype=like.dtype)


@dataclass
class Captures:
    values: dict[int, torch.Tensor] = field(default_factory=dict)  # layer -> [B, d] float32 cpu

    def get(self, layer: int) -> torch.Tensor:
        return self.values[layer]


Index = Union[int, torch.Tensor]
# A dict {name: Index} captures several positions in the same pass, e.g. {"last": -1, "inst": 57};
# Captures.values[layer] is then {name: [B, d]}.
Indices = Union[Index, dict[str, Index]]


def _grab(hs: torch.Tensor, idx: Index) -> torch.Tensor:
    if isinstance(idx, int):
        v = hs[:, idx, :]
    else:
        rows = torch.arange(hs.shape[0], device=hs.device)
        v = hs[rows, idx.to(hs.device), :]
    return v.detach().to(torch.float32).cpu()


def _split(output):
    if isinstance(output, tuple):
        return output[0], output
    return output, None


def _join(hs, packed):
    if packed is None:
        return hs
    return (hs,) + tuple(packed[1:])


@contextmanager
def residual_hooks(
    model: nn.Module,
    capture_layers: Iterable[int] = (),
    steering: Optional[SteeringSpec] = None,
    stop_after: Optional[int] = None,
    capture_index: Indices = -1,
) -> Iterator[Captures]:
    """Register read/steer/stop hooks for the duration of the `with` block.

    capture_index: int (same position for every row; negative counts from the end), a
    LongTensor [B] of absolute positions (one per row, e.g. instruction-end tokens), or a dict
    of named indices to capture several positions at once.
    """
    layers = decoder_layers(model)
    cap = set(int(i) for i in capture_layers)
    caps = Captures()
    handles = []

    def make_hook(i: int):
        def hook(module, args, output):
            hs, packed = _split(output)
            if i in cap and i not in caps.values:
                if isinstance(capture_index, dict):
                    caps.values[i] = {k: _grab(hs, v) for k, v in capture_index.items()}
                else:
                    caps.values[i] = _grab(hs, capture_index)
            changed = False
            if steering is not None and i == steering.layer:
                add = steering.delta(hs)
                if steering.positions == "all":
                    hs = hs + add
                elif steering.positions == "last":
                    hs = hs.clone()
                    hs[:, -1, :] += add
                else:
                    raise ValueError(f"unknown positions={steering.positions!r}")
                changed = True
            if stop_after is not None and i == stop_after:
                raise StopForward
            return _join(hs, packed) if changed else None

        return hook

    needed = set(cap)
    if steering is not None:
        needed.add(steering.layer)
    if stop_after is not None:
        needed.add(stop_after)
    try:
        for i in sorted(needed):
            handles.append(layers[i].register_forward_hook(make_hook(i)))
        yield caps
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def read_residuals(
    model: nn.Module,
    input_ids: torch.Tensor,
    layers: Iterable[int],
    attention_mask: Optional[torch.Tensor] = None,
    capture_index: Indices = -1,
    steering: Optional[SteeringSpec] = None,
) -> dict:
    """Truncated forward pass that returns {layer: [B, d]} and skips blocks after max(layers)."""
    layers = sorted(set(int(i) for i in layers))
    if not layers:
        return {}
    with residual_hooks(
        model, layers, steering=steering, stop_after=layers[-1], capture_index=capture_index
    ) as caps:
        try:
            model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        except StopForward:
            pass
    return dict(caps.values)
