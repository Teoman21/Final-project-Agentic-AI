# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
"""Hugging Face backend: the three things the ReAct loop needs from a white-box model.

    encode(messages, tools) -> Encoded        render the chat template, tokenize
    read(enc, layers) -> {pos: {l: h}}        truncated forward pass (monitor read before acting)
    generate(enc, steering, capture_layers)   greedy decoding with steering hooks active,
                                              capturing layer states from the prefill for free

The agent never touches torch directly, so tests can swap in a scripted fake backend.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import torch

from .config import GenerationConfig
from .hooks import SteeringSpec, read_residuals, residual_hooks
from .model import model_device, num_layers, sync

_END_STRINGS = ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<end_of_turn>")


@dataclass
class Encoded:
    ids: torch.Tensor  # [1, T] on the model's device
    text: str
    inst_index: int  # last content token of the latest message (token before the last <|im_end|>)

    @property
    def n_tokens(self) -> int:
        return int(self.ids.shape[1])


# Both read positions are captured in the same pass, so runs can compare them later:
#   last  the final context token (after "<|im_start|>assistant\n"); MechSuits' position
#   inst  the last content token of the newest message (user task, or tool result); where h is fit
POSITIONS = ("last", "inst")


@dataclass
class Generation:
    text: str
    completion_tokens: int
    hit_max_tokens: bool
    captures: dict[str, dict[int, torch.Tensor]] = field(default_factory=dict)  # pos -> layer -> [d]


def _by_position(caps: dict) -> dict[str, dict[int, torch.Tensor]]:
    return {p: {l: v[p][0] for l, v in caps.items()} for p in POSITIONS}


class HFBackend:
    def __init__(self, model, tokenizer, gen: Optional[GenerationConfig] = None):
        self.model = model
        self.tok = tokenizer
        self.gen = gen or GenerationConfig()
        self.device = model_device(model)
        self.n_layers = num_layers(model)
        eos = model.generation_config.eos_token_id
        eos = [eos] if isinstance(eos, int) else list(eos or [])
        self.eos_ids = set(eos) | {tokenizer.eos_token_id}
        self.im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
        if self.im_end_id == tokenizer.unk_token_id:
            self.im_end_id = None
        else:
            self.eos_ids.add(self.im_end_id)
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    def sync(self) -> None:
        sync(self.device)

    # ------------------------------------------------------------------------------------
    def encode(self, messages: list[dict], tools: Optional[list[dict]] = None) -> Encoded:
        # enable_thinking=False turns off Qwen3's reasoning block (we never use it, for any model,
        # so conditions and models stay comparable); templates without the flag ignore it.
        text = self.tok.apply_chat_template(
            messages, tools=tools or None, tokenize=False, add_generation_prompt=True,
            enable_thinking=False
        )
        ids = self.tok(text, add_special_tokens=False, return_tensors="pt").input_ids
        inst = ids.shape[1] - 1
        if self.im_end_id is not None:
            hits = (ids[0] == self.im_end_id).nonzero().flatten()
            if len(hits):
                inst = int(hits[-1]) - 1
        return Encoded(ids=ids.to(self.device), text=text, inst_index=inst)

    @staticmethod
    def _indices(enc: Encoded) -> dict[str, int]:
        return {"last": -1, "inst": enc.inst_index}

    def read(self, enc: Encoded, layers: Sequence[int]) -> dict[str, dict[int, torch.Tensor]]:
        """Truncated forward pass: {position: {layer: [d]}} for both read positions."""
        return _by_position(read_residuals(self.model, enc.ids, layers, capture_index=self._indices(enc)))

    @torch.no_grad()
    def generate(
        self,
        enc: Encoded,
        steering: Optional[SteeringSpec] = None,
        capture_layers: Sequence[int] = (),
    ) -> Generation:
        T = enc.n_tokens
        with residual_hooks(
            self.model, capture_layers, steering=steering, capture_index=self._indices(enc)
        ) as caps:
            out = self.model.generate(
                input_ids=enc.ids,
                attention_mask=torch.ones_like(enc.ids),
                max_new_tokens=self.gen.max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                repetition_penalty=self.gen.repetition_penalty,
                pad_token_id=self.pad_id,
            )
        new = out[0, T:].tolist()
        n, ended = len(new), False
        for i, t in enumerate(new):
            if t in self.eos_ids:
                n, ended = i + 1, True
                break
        text = self.tok.decode(new[:n], skip_special_tokens=False)
        for s in _END_STRINGS:
            text = text.replace(s, "")
        return Generation(
            text=text.strip(),
            completion_tokens=n,
            hit_max_tokens=(not ended) and n >= self.gen.max_new_tokens,
            captures=_by_position(caps.values),
        )
