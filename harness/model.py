# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
"""Model loading and small device helpers."""

from __future__ import annotations

import torch
from torch import nn

from .config import ModelConfig


def pick_device(pref: str = "auto") -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def pick_dtype(pref: str, device: torch.device) -> torch.dtype:
    if pref != "auto":
        return getattr(torch, pref)
    if device.type == "cuda":
        return torch.bfloat16
    # MPS/CPU: float32 is the safe default for small models on a laptop.
    return torch.float32


def sync(device: torch.device) -> None:
    """Wait for queued GPU work so wall-clock timings are honest."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def load_model(cfg: ModelConfig):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = pick_device(cfg.device)
    dtype = pick_dtype(cfg.dtype, device)
    tok = AutoTokenizer.from_pretrained(cfg.name)
    import transformers
    from packaging.version import Version

    # transformers >= 4.56 renamed `torch_dtype` to `dtype`; older versions would silently
    # ignore an unknown `dtype` kwarg and load float32, so pick the name by version.
    key = "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"
    model = AutoModelForCausalLM.from_pretrained(cfg.name, **{key: dtype})
    model.to(device).eval()
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return model, tok


def supports_thinking_switch(tokenizer) -> bool:
    """True for chat templates with Qwen3's `enable_thinking` switch."""
    return "enable_thinking" in str(getattr(tokenizer, "chat_template", "") or "")


def render_chat(tokenizer, messages: list[dict], tools=None, thinking: bool = False) -> str:
    """The chat template with the generation prompt, as text. Every place that builds a prompt
    for the model (agent, directions, MechSuits extraction) goes through here, so the thinking
    setting is the same everywhere. Qwen2.5's template has no switch and renders as before."""
    kw = {"enable_thinking": bool(thinking)} if supports_thinking_switch(tokenizer) else {}
    return tokenizer.apply_chat_template(messages, tools=tools or None, tokenize=False,
                                         add_generation_prompt=True, **kw)


def decoder_layers(model: nn.Module) -> nn.ModuleList:
    """The list of transformer blocks (Qwen2 / Llama / Gemma / Mistral layout)."""
    inner = getattr(model, "model", model)
    layers = getattr(inner, "layers", None)
    if layers is None:
        raise ValueError(f"cannot find decoder layers on {type(model).__name__}")
    return layers


def num_layers(model: nn.Module) -> int:
    return len(decoder_layers(model))


def hidden_size(model: nn.Module) -> int:
    return int(model.config.hidden_size)


def model_device(model: nn.Module) -> torch.device:
    return next(model.parameters()).device
