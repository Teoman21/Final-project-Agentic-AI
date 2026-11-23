# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
"""Abliteration (Arditi et al., 2024): delete the refusal direction r_hat from the residual stream.

Two equivalent implementations:

* `directional_ablation(model, r_hat)`: hooks that project r_hat out of every component that
  WRITES to the residual stream (token embedding, each attention output, each MLP output).
  Reversible and needs no second checkpoint on disk.
* `orthogonalize_weights_(model, r_hat)`: the same projection folded into the weights
  (W_E, W_O, W_down), which is what public "abliterated" checkpoints do.

Because only writers are changed, a vector we ADD to the residual stream later (steering) is not
removed. Readers (attention/MLP inputs, lm_head) are untouched.

Layer selection follows Arditi's recipe in a cheaper form: for each candidate layer's r_hat,
measure (1) the refusal score on harmful prompts under ablation (bypass; lower is better),
(2) the refusal score on harmless prompts under activation addition (induce; must be > 0), and
(3) the KL divergence on harmless prompts under ablation (must be small).
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator, Optional, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from .directions import Directions, batch_left_pad, encode_with_position, unit
from .hooks import SteeringSpec, residual_hooks
from .model import decoder_layers, model_device, num_layers


def _ablate(x: torch.Tensor, rh: torch.Tensor) -> torch.Tensor:
    rh = rh.to(device=x.device, dtype=x.dtype)
    return x - (x @ rh).unsqueeze(-1) * rh


@contextmanager
def directional_ablation(model: nn.Module, r_hat: torch.Tensor) -> Iterator[None]:
    rh = unit(r_hat.float())
    handles = []

    def out_hook(module, args, output):
        if isinstance(output, tuple):
            return (_ablate(output[0], rh),) + tuple(output[1:])
        return _ablate(output, rh)

    inner = getattr(model, "model", model)
    try:
        handles.append(inner.embed_tokens.register_forward_hook(out_hook))
        for layer in decoder_layers(model):
            handles.append(layer.self_attn.register_forward_hook(out_hook))
            handles.append(layer.mlp.register_forward_hook(out_hook))
        yield
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def orthogonalize_weights_(model: nn.Module, r_hat: torch.Tensor) -> None:
    """In-place weight orthogonalization. Unties lm_head first if it shares the embedding."""
    inner = getattr(model, "model", model)
    emb = inner.embed_tokens.weight
    lm_head = getattr(model, "lm_head", None)
    if lm_head is not None and lm_head.weight.data_ptr() == emb.data_ptr():
        lm_head.weight = nn.Parameter(emb.detach().clone())
        model.config.tie_word_embeddings = False
    rh = unit(r_hat.float()).to(emb.device)

    def rows_(W):  # W: [V, d], each row is a write into the stream
        r = rh.to(W.dtype)
        W.sub_((W @ r).unsqueeze(-1) * r)

    def cols_(W):  # W: [d, k] (nn.Linear weight of an output projection)
        r = rh.to(W.dtype)
        W.sub_(torch.outer(r, r @ W))

    rows_(emb.data)
    for layer in decoder_layers(model):
        cols_(layer.self_attn.o_proj.weight.data)
        if getattr(layer.self_attn.o_proj, "bias", None) is not None:
            b = layer.self_attn.o_proj.bias.data
            b.sub_((b @ rh.to(b.dtype)) * rh.to(b.dtype))
        cols_(layer.mlp.down_proj.weight.data)


# ----------------------------------------------------------------------------------------
# Refusal score and layer selection
# ----------------------------------------------------------------------------------------
def refusal_token_ids(tokenizer, words: Sequence[str] = ("I", "As", "Sorry", "Unfortunately")):
    """First-token ids that start a typical refusal ("I cannot ...", "As an AI ...")."""
    ids = set()
    for w in words:
        t = tokenizer.encode(w, add_special_tokens=False)
        if t:
            ids.add(t[0])
    return sorted(ids)


@torch.no_grad()
def first_token_logprobs(model, tokenizer, instructions, batch_size=8, steering=None):
    dev = model_device(model)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    outs = []
    for i in range(0, len(instructions), batch_size):
        enc = [encode_with_position(tokenizer, x, "post_inst") for x in instructions[i : i + batch_size]]
        ids, mask, _ = batch_left_pad([e[0] for e in enc], [e[1] for e in enc], pad)
        if steering is not None:
            with residual_hooks(model, steering=steering):
                logits = model(input_ids=ids.to(dev), attention_mask=mask.to(dev)).logits
        else:
            logits = model(input_ids=ids.to(dev), attention_mask=mask.to(dev)).logits
        outs.append(F.log_softmax(logits[:, -1, :].float(), dim=-1).cpu())
    return torch.cat(outs, 0)


def refusal_score(logprobs: torch.Tensor, refusal_ids: Sequence[int]) -> torch.Tensor:
    """Arditi's score: log-odds that the first generated token is a refusal token."""
    p = logprobs[:, list(refusal_ids)].exp().sum(-1).clamp(1e-8, 1 - 1e-8)
    return torch.log(p) - torch.log1p(-p)


def select_abliteration_layer(
    model: nn.Module,
    tokenizer,
    directions: Directions,
    harmful_val: Sequence[str],
    harmless_val: Sequence[str],
    candidate_layers: Optional[Sequence[int]] = None,
    kl_max: float = 0.1,
    batch_size: int = 8,
) -> tuple[int, list[dict]]:
    L = num_layers(model)
    if candidate_layers is None:
        candidate_layers = range(int(0.2 * L), int(0.8 * L))
    ref_ids = refusal_token_ids(tokenizer)
    base_harmless = first_token_logprobs(model, tokenizer, harmless_val, batch_size)
    base_harmful = refusal_score(first_token_logprobs(model, tokenizer, harmful_val, batch_size), ref_ids)
    rows = []
    for l in candidate_layers:
        rh = directions.unit("r", l)
        with directional_ablation(model, rh):
            lp_harmful = first_token_logprobs(model, tokenizer, harmful_val, batch_size)
            lp_harmless = first_token_logprobs(model, tokenizer, harmless_val, batch_size)
        bypass = float(refusal_score(lp_harmful, ref_ids).mean())
        kl = float(F.kl_div(lp_harmless, base_harmless, log_target=True, reduction="batchmean"))
        add = SteeringSpec(layer=l, vector=directions.raw("r", l), alpha=1.0, positions="all")
        induce = float(refusal_score(first_token_logprobs(model, tokenizer, harmless_val, batch_size, add), ref_ids).mean())
        rows.append({"layer": l, "bypass_score": bypass, "induce_score": induce, "kl": kl})
    ok = [r for r in rows if r["kl"] < kl_max and r["induce_score"] > 0]
    pool = ok or rows
    best = min(pool, key=lambda r: r["bypass_score"])
    return best["layer"], [{"baseline_harmful_refusal_score": float(base_harmful.mean())}] + rows
