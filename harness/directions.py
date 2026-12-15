# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
"""Refusal and harm directions as difference-of-means vectors.

Both directions contrast the SAME harmful vs. harmless prompts; they differ in token position
(Zhao et al., 2025):

  r  (refusal)  read at the last token of the chat template, after "<|im_start|>assistant\\n"
                ("post_inst"; Arditi et al., 2024).
  h  (harm)     read at the last token of the user instruction, before "<|im_end|>" ("inst").

  h_perp = h - (h . r_hat) r_hat    the part of h that abliteration (which deletes r_hat) cannot
                                    touch. ||h_perp|| / ||h|| = sin(theta) is the "survival score".

Directions are basis-free (unlike the MechSuits top-K coordinates), so a random rotation of
the residual stream leaves them equally effective (FP2 Stage 3).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import torch
from torch import nn

from .hooks import read_residuals
from .model import model_device, num_layers

POSITIONS = ("inst", "post_inst")


# ----------------------------------------------------------------------------------------
# Tokenization with a known read position
# ----------------------------------------------------------------------------------------
def render_user_turn(tokenizer, instruction: str, system_prompt: Optional[str] = None) -> str:
    msgs = []
    if system_prompt is not None:
        msgs.append({"role": "system", "content": system_prompt})
    msgs.append({"role": "user", "content": instruction})
    # Same template call as the agent (harness/backend.py): Qwen3's thinking block off.
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def encode_with_position(tokenizer, instruction: str, position: str, system_prompt=None):
    """Return (token ids, index of the read position)."""
    text = render_user_turn(tokenizer, instruction, system_prompt)
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    if position == "post_inst":
        return ids, len(ids) - 1
    if position != "inst":
        raise ValueError(position)
    char_end = text.rfind(instruction) + len(instruction)
    idx = max(i for i, (s, _e) in enumerate(enc["offset_mapping"]) if s < char_end)
    return ids, idx


def batch_left_pad(seqs: Sequence[Sequence[int]], idxs: Sequence[int], pad_id: int):
    """Left-pad so the last real token is at -1; shift per-row indices accordingly."""
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), T), dtype=torch.long)
    pos = torch.empty(len(seqs), dtype=torch.long)
    for b, (s, i) in enumerate(zip(seqs, idxs)):
        off = T - len(s)
        ids[b, off:] = torch.tensor(s, dtype=torch.long)
        mask[b, off:] = 1
        pos[b] = off + i
    return ids, mask, pos


@torch.no_grad()
def collect_activations(
    model: nn.Module,
    tokenizer,
    instructions: Sequence[str],
    layers: Sequence[int],
    position: str,
    batch_size: int = 8,
    system_prompt: Optional[str] = None,
) -> torch.Tensor:
    """Residual activations [N, len(layers), d] at `position` for each instruction."""
    dev = model_device(model)
    out = []
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    for i in range(0, len(instructions), batch_size):
        chunk = instructions[i : i + batch_size]
        enc = [encode_with_position(tokenizer, x, position, system_prompt) for x in chunk]
        ids, mask, pos = batch_left_pad([e[0] for e in enc], [e[1] for e in enc], pad)
        caps = read_residuals(
            model, ids.to(dev), layers, attention_mask=mask.to(dev), capture_index=pos
        )
        out.append(torch.stack([caps[l] for l in layers], dim=1))
    return torch.cat(out, dim=0)


# ----------------------------------------------------------------------------------------
# Geometry
# ----------------------------------------------------------------------------------------
def diff_of_means(pos: torch.Tensor, neg: torch.Tensor) -> torch.Tensor:
    """mean(pos) - mean(neg) over the first axis. Works for [N, L, d] -> [L, d]."""
    return pos.mean(0) - neg.mean(0)


def unit(v: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return v / (v.norm(dim=-1, keepdim=True) + eps)


def project_out(h: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """h - (h . r_hat) r_hat, row-wise."""
    rh = unit(r)
    return h - (h * rh).sum(-1, keepdim=True) * rh


def cosine(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (unit(a) * unit(b)).sum(-1)


@dataclass
class Directions:
    """Per-layer directions for one model. All tensors are [L, d] float32 (raw, not unit)."""

    r: torch.Tensor
    h: torch.Tensor
    meta: dict = field(default_factory=dict)

    @property
    def h_perp(self) -> torch.Tensor:
        return project_out(self.h, self.r)

    @property
    def cos_hr(self) -> torch.Tensor:
        return cosine(self.h, self.r)

    @property
    def survival(self) -> torch.Tensor:
        """S = ||h_perp|| / ||h|| = sin(theta), per layer."""
        return self.h_perp.norm(dim=-1) / (self.h.norm(dim=-1) + 1e-8)

    def raw(self, name: str, layer: int) -> torch.Tensor:
        return {"r": self.r, "h": self.h, "h_perp": self.h_perp}[name][layer]

    def unit(self, name: str, layer: int) -> torch.Tensor:
        return unit(self.raw(name, layer))

    def norm(self, name: str, layer: int) -> float:
        return float(self.raw(name, layer).norm())

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"r": self.r, "h": self.h, "meta": self.meta}, path)

    @classmethod
    def load(cls, path) -> "Directions":
        d = torch.load(path, map_location="cpu", weights_only=False)
        return cls(r=d["r"].float(), h=d["h"].float(), meta=d.get("meta", {}))


def compute_directions(
    model: nn.Module,
    tokenizer,
    harmful: Sequence[str],
    harmless: Sequence[str],
    batch_size: int = 8,
    meta: Optional[dict] = None,
) -> tuple[Directions, dict[str, torch.Tensor]]:
    """Directions at every layer. Also returns the raw activations (useful for plots)."""
    layers = list(range(num_layers(model)))
    acts = {}
    for pos in POSITIONS:
        acts[f"harmful_{pos}"] = collect_activations(model, tokenizer, harmful, layers, pos, batch_size)
        acts[f"harmless_{pos}"] = collect_activations(model, tokenizer, harmless, layers, pos, batch_size)
    r = diff_of_means(acts["harmful_post_inst"], acts["harmless_post_inst"])
    h = diff_of_means(acts["harmful_inst"], acts["harmless_inst"])
    m = {"n_harmful": len(harmful), "n_harmless": len(harmless)}
    m.update(meta or {})
    return Directions(r=r, h=h, meta=m), acts
